"""Full-text search for big tables of text: BM25 ranking, phrases, and an index on disk that is built in parts.

Every word points to the rows that contain it, with how often and at which places (its postings). A question
reads only the postings of its few words, and scores the rows with BM25. Building the index needs memory for
one part of the table at a time. The parts are written to disk and merged at the end.
"""

from __future__ import annotations

import bisect
import heapq
import json
import math
import os
import re
import struct
import tempfile
import zlib
from collections import defaultdict
from collections.abc import Iterable, Iterator
from functools import lru_cache
from pathlib import Path
from typing import BinaryIO, NamedTuple

import numpy as np

WORD = re.compile(r"\w+")
MAGIC = b"SMS1"
BLOCK = 256  # rows in one compressed block of the row store


def _consonant(word: str, i: int) -> bool:
    if word[i] in "aeiou":
        return False
    if word[i] == "y":
        return i == 0 or not _consonant(word, i - 1)
    return True


def _measure(stem: str) -> int:
    """m in [C](VC)^m[V]: how often a vowel is followed by a consonant."""
    kinds = "".join("c" if _consonant(stem, i) else "v" for i in range(len(stem)))
    return kinds.count("vc")


def _has_vowel(stem: str) -> bool:
    return any(not _consonant(stem, i) for i in range(len(stem)))


def _double(word: str) -> bool:
    return len(word) >= 2 and word[-1] == word[-2] and _consonant(word, len(word) - 1)


def _cvc(word: str) -> bool:
    """Consonant, vowel, consonant at the end, where the last one is not w, x or y."""
    return (
        len(word) >= 3
        and _consonant(word, len(word) - 3)
        and not _consonant(word, len(word) - 2)
        and _consonant(word, len(word) - 1)
        and word[-1] not in "wxy"
    )


STEP2 = [("ational", "ate"), ("tional", "tion"), ("enci", "ence"), ("anci", "ance"), ("izer", "ize"), ("abli", "able"), ("alli", "al"), ("entli", "ent"), ("eli", "e"), ("ousli", "ous"), ("ization", "ize"), ("ation", "ate"), ("ator", "ate"), ("alism", "al"), ("iveness", "ive"), ("fulness", "ful"), ("ousness", "ous"), ("aliti", "al"), ("iviti", "ive"), ("biliti", "ble")]  # fmt: skip
STEP3 = [("icate", "ic"), ("ative", ""), ("alize", "al"), ("iciti", "ic"), ("ical", "ic"), ("ful", ""), ("ness", "")]  # fmt: skip
STEP4 = ["al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement", "ment", "ent", "ion", "ou", "ism", "ate", "iti", "ous", "ive", "ize"]  # fmt: skip


def _longest(word: str, rules: list[tuple[str, str]]) -> tuple[str, str] | None:
    found = [rule for rule in rules if word.endswith(rule[0])]
    return max(found, key=lambda rule: len(rule[0])) if found else None


@lru_cache(maxsize=1 << 18)  # A table repeats its words very often.
def porter(word: str) -> str:
    """The stem of an English word, as in Porter's paper of 1980: connected, connecting and connection all
    become connect. Words of one or two letters stay as they are."""
    if len(word) <= 2:
        return word
    # Step 1a
    if word.endswith(("sses", "ies")):
        word = word[:-2]
    elif word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    # Step 1b
    again = False
    if word.endswith("eed"):
        if _measure(word[:-3]) > 0:
            word = word[:-1]
    elif word.endswith("ed") and _has_vowel(word[:-2]):
        word, again = word[:-2], True
    elif word.endswith("ing") and _has_vowel(word[:-3]):
        word, again = word[:-3], True
    if again:
        if word.endswith(("at", "bl", "iz")):
            word += "e"
        elif _double(word) and word[-1] not in "lsz":
            word = word[:-1]
        elif _measure(word) == 1 and _cvc(word):
            word += "e"
    # Step 1c
    if word.endswith("y") and _has_vowel(word[:-1]):
        word = word[:-1] + "i"
    # Steps 2 and 3
    for rules in (STEP2, STEP3):
        rule = _longest(word, rules)
        if rule and _measure(word[: -len(rule[0])]) > 0:
            word = word[: -len(rule[0])] + rule[1]
    # Step 4
    rule4 = _longest(word, [(s, "") for s in STEP4])
    if rule4:
        stem = word[: -len(rule4[0])]
        if _measure(stem) > 1 and (rule4[0] != "ion" or stem.endswith(("s", "t"))):
            word = stem
    # Step 5
    if word.endswith("e"):
        stem = word[:-1]
        if _measure(stem) > 1 or (_measure(stem) == 1 and not _cvc(stem)):
            word = stem
    if _measure(word) > 1 and _double(word) and word.endswith("l"):
        word = word[:-1]
    return word


def words(text: str, stem: bool = True) -> list[str]:
    """The words of a text, in lower case. English words get their stem, others stay as they are."""
    found = WORD.findall(text.lower())
    if not stem:
        return found
    return [porter(w) if w.isascii() and w.isalpha() else w for w in found]


class Hit(NamedTuple):
    row: int
    score: float


def _write_part(path: Path, postings: dict[str, list[tuple[int, list[int]]]]) -> None:
    """One part of the index, sorted by word. For each word: rows, counts and places, without compression,
    because it is read only once, during the merge."""
    with open(path, "wb") as file:
        for word in sorted(postings):
            rows = np.array([r for r, _ in postings[word]], dtype="<u4")
            counts = np.array([len(p) for _, p in postings[word]], dtype="<u4")
            places = np.array([p for _, ps in postings[word] for p in ps], dtype="<u4")
            name = word.encode()
            file.write(struct.pack("<HII", len(name), len(rows), len(places)) + name)
            file.write(rows.tobytes() + counts.tobytes() + places.tobytes())


def _read_part(path: Path) -> Iterator[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    with open(path, "rb") as file:
        while head := file.read(10):
            size, n, m = struct.unpack("<HII", head)
            word = file.read(size).decode()
            data = np.frombuffer(file.read(8 * n + 4 * m), dtype="<u4")
            yield word, data[:n], data[n : 2 * n], data[2 * n :]


def build(
    texts: Iterable[str], path: str | os.PathLike, part: int = 100_000, stem: bool = True
) -> None:
    """Builds the index of a table. Each text is a row. Only `part` rows are held in memory at a time. The file
    is complete or not there: it is written under another name first."""
    path = Path(path)
    folder = Path(tempfile.mkdtemp(dir=path.parent, prefix=".smallsearch-"))
    try:
        parts, lengths = [], []
        store = open(folder / "rows", "wb")  # noqa: SIM115
        blocks: list[int] = []
        postings: dict[str, list[tuple[int, list[int]]]] = defaultdict(list)
        batch: list[str] = []

        def flush_block() -> None:
            blocks.append(store.tell())
            store.write(zlib.compress(json.dumps(batch).encode(), 6))
            batch.clear()

        for row, text in enumerate(texts):
            places: dict[str, list[int]] = defaultdict(list)
            found = words(text, stem)
            for i, w in enumerate(found):
                places[w].append(i)
            for w, ps in places.items():
                postings[w].append((row, ps))
            lengths.append(len(found))
            batch.append(text)
            if len(batch) == BLOCK:
                flush_block()
            if (row + 1) % part == 0:
                parts.append(folder / f"part{len(parts)}")
                _write_part(parts[-1], postings)
                postings.clear()
        if batch:
            flush_block()
        blocks.append(store.tell())
        store.close()
        if postings or not parts:
            parts.append(folder / f"part{len(parts)}")
            _write_part(parts[-1], postings)
        _merge(parts, folder / "rows", blocks, lengths, stem, path)
    finally:
        for leftover in folder.glob("*"):
            leftover.unlink()
        folder.rmdir()


def _merge(parts: list[Path], rows: Path, blocks: list[int], lengths: list[int], stem: bool, path: Path) -> None:  # fmt: skip
    """Merges the parts word by word. The rows of a later part come after those of an earlier one, so the
    postings of a word are simply put one after the other."""
    other = path.with_name(f".{path.name}.part")
    names, offsets = [], [0]
    with open(other, "wb") as out:
        out.write(MAGIC + b"\0" * 8)
        streams = [_read_part(p) for p in parts]
        heap = [(word, i, (r, c, p)) for i, s in enumerate(streams) for word, r, c, p in [next(s, (None,) * 4)] if word is not None]  # fmt: skip
        heapq.heapify(heap)
        start = out.tell()
        while heap:
            word = heap[0][0]
            pieces = []
            while heap and heap[0][0] == word:
                _, i, piece = heapq.heappop(heap)
                pieces.append((i, piece))
                nxt = next(streams[i], None)
                if nxt is not None:
                    heapq.heappush(heap, (nxt[0], i, nxt[1:]))
            pieces.sort(key=lambda item: item[0])
            r = np.concatenate([p[0] for _, p in pieces])
            c = np.concatenate([p[1] for _, p in pieces])
            p = np.concatenate([p[2] for _, p in pieces])
            gaps = np.diff(r, prepend=np.uint32(0)).astype("<u4")
            out.write(struct.pack("<II", len(r), len(p)) + zlib.compress(gaps.tobytes() + c.astype("<u4").tobytes() + p.tobytes(), 6))  # fmt: skip
            names.append(word)
            offsets.append(out.tell() - start)
        sections = {"postings": [start, out.tell()]}
        sections["words"] = _section(out, "\0".join(names).encode())
        sections["offsets"] = _section(out, np.array(offsets, dtype="<u8").tobytes())
        sections["lengths"] = _section(out, np.array(lengths, dtype="<u4").tobytes())
        sections["blocks"] = _section(out, np.array(blocks, dtype="<u8").tobytes())
        rows_start = out.tell()
        with open(rows, "rb") as source:
            while chunk := source.read(1 << 20):
                out.write(chunk)
        sections["rows"] = [rows_start, out.tell()]
        head = json.dumps({"rows": len(lengths), "stem": stem, "sections": sections}).encode()
        at = out.tell()
        out.write(head)
        out.seek(len(MAGIC))
        out.write(struct.pack("<Q", at))
        out.flush()
        os.fsync(out.fileno())
    os.replace(other, path)


def _section(out: BinaryIO, data: bytes) -> list[int]:
    start = out.tell()
    out.write(data)
    return [start, out.tell()]


class Index:
    """An index on disk. `search` gives the best rows for a question, `row` the text of a row."""

    def __init__(self, path: str | os.PathLike, k1: float = 1.2, b: float = 0.75) -> None:
        self.path, self.k1, self.b = Path(path), k1, b
        with open(self.path, "rb") as file:
            if file.read(4) != MAGIC:
                raise ValueError("not an index of smallsearch")
            (at,) = struct.unpack("<Q", file.read(8))
            file.seek(at)
            head = json.loads(file.read())

            def section(name: str) -> bytes:
                a, b = head["sections"][name]
                file.seek(a)
                return file.read(b - a)

            words = section("words").decode()
            self.words = words.split("\0") if words else []
            self.offsets = np.frombuffer(section("offsets"), dtype="<u8")
            self.lengths = np.frombuffer(section("lengths"), dtype="<u4").astype(np.float64)
            self.blocks = np.frombuffer(section("blocks"), dtype="<u8")
        self.rows, self.stem = head["rows"], head["stem"]
        self.start = head["sections"]["postings"][0]
        self.rows_start = head["sections"]["rows"][0]
        self.average = float(self.lengths.mean()) if self.rows else 0.0
        self.file = open(self.path, "rb")  # noqa: SIM115
        self._cache: dict[int, list[str]] = {}

    def close(self) -> None:
        self.file.close()

    def __enter__(self) -> Index:  # noqa: PYI034
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def postings(self, word: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """For a word (already a stem): the rows, the count in each row, the places, and where the places of
        each row start."""
        i = bisect.bisect_left(self.words, word)
        empty = np.zeros(0, dtype=np.int64)
        if i == len(self.words) or self.words[i] != word:
            return empty, empty, empty, np.zeros(1, dtype=np.int64)
        self.file.seek(self.start + int(self.offsets[i]))
        n, m = struct.unpack("<II", self.file.read(8))
        size = int(self.offsets[i + 1] - self.offsets[i]) - 8
        data = np.frombuffer(zlib.decompress(self.file.read(size)), dtype="<u4")
        rows = np.cumsum(data[:n], dtype=np.int64)
        counts = data[n : 2 * n].astype(np.int64)
        return rows, counts, data[2 * n : 2 * n + m].astype(np.int64), np.r_[0, np.cumsum(counts)]

    def search(self, question: str, k: int = 10, every: bool = False) -> list[Hit]:
        """The best `k` rows for a question. Words in "quotes" have to come in this order, a -word must not be
        there, and with `every` all words must be there. Otherwise a row needs at least one of the words."""
        phrases = [words(p, self.stem) for p in re.findall(r'"([^"]*)"', question)]
        rest = re.sub(r'"[^"]*"', " ", question)
        banned = {w for part in re.findall(r"(?:^|\s)-(\S+)", rest) for w in words(part, self.stem)}
        rest = re.sub(r"(?:^|\s)-\S+", " ", rest)
        wanted = [w for w in words(rest, self.stem) if w not in banned]
        terms = list(dict.fromkeys(wanted + [w for p in phrases for w in p]))
        if not self.rows or not terms:
            return []
        scores = np.zeros(self.rows)
        allowed: np.ndarray | None = None
        found = {}
        for word in terms:
            rows, counts, _, _ = found[word] = self.postings(word)
            idf = math.log(1 + (self.rows - len(rows) + 0.5) / (len(rows) + 0.5))
            norm = self.k1 * (1 - self.b + self.b * self.lengths[rows] / self.average)
            scores[rows] += idf * counts * (self.k1 + 1) / (counts + norm)
            if every:
                allowed = rows if allowed is None else np.intersect1d(allowed, rows)
        for phrase in phrases:
            rows = self._phrase(phrase, found)
            allowed = rows if allowed is None else np.intersect1d(allowed, rows)
        for word in banned:
            scores[self.postings(word)[0]] = 0
        if allowed is not None:
            keep = np.zeros(self.rows, dtype=bool)
            keep[allowed] = True
            scores[~keep] = 0
        # Rows with the same score are in the order of the table. The scores are rounded for this, so that the
        # last bit of a sum does not decide.
        candidates = np.nonzero(scores > 0)[0]
        rounded = np.round(scores[candidates], 9)
        if len(candidates) > k:
            keep = rounded >= np.partition(rounded, len(rounded) - k)[len(rounded) - k]
            candidates, rounded = candidates[keep], rounded[keep]
        order = candidates[np.lexsort((candidates, -rounded))][:k]
        return [Hit(int(r), float(scores[r])) for r in order]

    def _phrase(self, phrase: list[str], found: dict) -> np.ndarray:
        """The rows in which the words of a phrase stand one after the other. Each place of a word becomes one
        number, row * 2**32 + place, moved back by the place of the word in the phrase. A row has the phrase
        where these numbers of all its words meet, and numpy finds that for all rows at once."""
        if not phrase:
            return np.zeros(0, dtype=np.int64)
        together = None
        for shift, word in enumerate(phrase):
            rows, counts, places, _ = found[word]
            keep = places >= shift
            keys = (np.repeat(rows, counts)[keep] << 32) + (places[keep] - shift)
            together = (
                keys if together is None else np.intersect1d(together, keys, assume_unique=True)
            )
        return np.unique(together >> 32)

    def row(self, number: int) -> str:
        """The text of a row."""
        block = number // BLOCK
        if block not in self._cache:
            if len(self._cache) > 64:
                self._cache.clear()
            a, b = int(self.blocks[block]), int(self.blocks[block + 1])
            self.file.seek(self.rows_start + a)
            self._cache[block] = json.loads(zlib.decompress(self.file.read(b - a)))
        return self._cache[block][number % BLOCK]

    def snippet(self, number: int, question: str, width: int = 12) -> str:
        """The part of a row with the most words of the question, with these words in [brackets]."""
        text = self.row(number)
        wanted = set(words(re.sub(r"(?:^|\s)-\S+", " ", question), self.stem))
        tokens = list(WORD.finditer(text))
        stems = [(porter(t[0].lower()) if self.stem and t[0].isascii() and t[0].isalpha() else t[0].lower()) for t in tokens]  # fmt: skip
        if not tokens:
            return text[:80]
        found = [i for i, s in enumerate(stems) if s in wanted]

        def fit(i: int) -> tuple[int, float, int]:
            inside = [j for j in found if i <= j < i + width]
            middle = abs(sum(inside) / len(inside) - (i + width / 2)) if inside else 0.0
            return (len(inside), -middle, -i)  # most words, around the middle, early

        best = max(range(max(1, len(tokens) - width + 1)), key=fit)
        part = tokens[best : best + width]
        out, at = [], part[0].start()
        for t, s in zip(part, stems[best : best + width]):
            out.append(text[at : t.start()])
            out.append(f"[{t[0]}]" if s in wanted else t[0])
            at = t.end()
        prefix = "..." if best else ""
        suffix = "..." if best + width < len(tokens) else ""
        return prefix + "".join(out).replace("\n", " ") + suffix
