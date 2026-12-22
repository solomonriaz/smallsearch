import math
import random
from collections import Counter

import numpy as np
import pytest

from smallsearch import Index, build, porter, words

# From Porter's paper, and words where this stemmer was compared with the one of NLTK that follows the paper.
STEMS = ["caresses", "caress", "ponies", "poni", "ties", "ti", "caress", "caress", "cats", "cat", "feed", "feed", "agreed", "agre", "plastered", "plaster", "bled", "bled", "motoring", "motor", "sing", "sing", "conflated", "conflat", "troubled", "troubl", "sized", "size", "hopping", "hop", "tanned", "tan", "falling", "fall", "hissing", "hiss", "fizzed", "fizz", "failing", "fail", "filing", "file", "happy", "happi", "sky", "sky", "relational", "relat", "conditional", "condit", "rational", "ration", "valenci", "valenc", "hesitanci", "hesit", "digitizer", "digit", "conformabli", "conform", "radicalli", "radic", "differentli", "differ", "vileli", "vile", "analogousli", "analog", "vietnamization", "vietnam", "predication", "predic", "operator", "oper", "feudalism", "feudal", "decisiveness", "decis", "hopefulness", "hope", "callousness", "callous", "formaliti", "formal", "sensitiviti", "sensit", "sensibiliti", "sensibl", "triplicate", "triplic", "formative", "form", "formalize", "formal", "electriciti", "electr", "electrical", "electr", "hopeful", "hope", "goodness", "good", "revival", "reviv", "allowance", "allow", "inference", "infer", "airliner", "airlin", "gyroscopic", "gyroscop", "adjustable", "adjust", "defensible", "defens", "irritant", "irrit", "replacement", "replac", "adjustment", "adjust", "dependent", "depend", "adoption", "adopt", "homologou", "homolog", "communism", "commun", "activate", "activ", "angulariti", "angular", "homologous", "homolog", "effective", "effect", "bowdlerize", "bowdler", "probate", "probat", "rate", "rate", "cease", "ceas", "controll", "control", "roll", "roll", "generalizations", "gener", "oscillators", "oscil"]  # fmt: skip


def test_porter():
    for word, stem in zip(STEMS[::2], STEMS[1::2]):
        assert porter(word) == stem, word
    assert [porter(w) for w in ("as", "is", "a", "")] == [
        "as",
        "is",
        "a",
        "",
    ]  # too short to change


def test_words():
    assert words("Connections, CONNECTED; connecting!") == ["connect"] * 3
    assert words("Grüße aus Köln 2026") == [
        "grüße",
        "au",
        "köln",
        "2026",
    ]  # English rules for English letters
    assert words("Running dogs", stem=False) == ["running", "dogs"]


def brute(texts, question_words, every=False, phrases=(), banned=()):
    """BM25 computed directly from the texts."""
    rows = [words(t) for t in texts]
    n, average = len(rows), sum(map(len, rows)) / max(len(rows), 1)
    terms = list(dict.fromkeys(list(question_words) + [w for p in phrases for w in p]))
    scores = []
    for row in rows:
        counts = Counter(row)
        score = 0.0
        for t in terms:
            df = sum(t in r for r in rows)
            if counts[t]:
                idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                score += (
                    idf * counts[t] * 2.2 / (counts[t] + 1.2 * (0.25 + 0.75 * len(row) / average))
                )
        ok = (not every or all(counts[t] for t in question_words)) and not any(counts[b] for b in banned)  # fmt: skip
        for p in phrases:
            ok &= any(row[i : i + len(p)] == p for i in range(len(row)))
        scores.append(score if ok else 0.0)
    return scores


VOCABULARY = ["connect", "connected", "connection", "server", "servers", "cat", "cats", "the", "mat", "red", "blue", "run", "running", "runs", "table", "tables", "search", "key"]  # fmt: skip


@pytest.mark.parametrize("seed", range(6))
def test_search_against_brute_force(tmp_path, seed):
    rng = random.Random(seed)
    texts = [" ".join(rng.choices(VOCABULARY, k=rng.randrange(0, 15))) for _ in range(rng.randrange(1, 300))]  # fmt: skip
    build(texts, tmp_path / "t.idx", part=rng.randrange(1, 40))
    with Index(tmp_path / "t.idx") as index:
        assert index.rows == len(texts)
        for _ in range(60):
            chosen = rng.sample(VOCABULARY, rng.randrange(1, 4))
            phrase = rng.sample(VOCABULARY, 2) if rng.random() < 0.3 else []
            banned = rng.choice(VOCABULARY) if rng.random() < 0.2 else ""
            every = rng.random() < 0.3
            question = " ".join(chosen) + (f' "{" ".join(phrase)}"' if phrase else "") + (f" -{banned}" if banned else "")  # fmt: skip
            stems = [w for w in words(" ".join(chosen)) if w not in words(banned)]
            expected = brute(texts, stems, every, [words(" ".join(phrase))] if phrase else [], words(banned))  # fmt: skip
            best = sorted((r for r, s in enumerate(expected) if s > 0), key=lambda r: (-round(expected[r], 9), r))[:10]  # fmt: skip
            hits = index.search(question, k=10, every=every)
            assert [h.row for h in hits] == best, question
            assert np.allclose([h.score for h in hits], [expected[r] for r in best])


def test_rows_come_back(tmp_path):
    texts = ["", "plain", "Grüße 🙂 \u2028 line", "x" * 10_000] + [f"row {i}" for i in range(700)]
    build(texts, tmp_path / "t.idx", part=100)
    with Index(tmp_path / "t.idx") as index:
        assert [index.row(i) for i in range(len(texts))] == texts
        assert index.search("row 699")[0].row == len(texts) - 1


def test_small_indexes(tmp_path):
    build([], tmp_path / "empty.idx")
    with Index(tmp_path / "empty.idx") as index:
        assert index.rows == 0 and index.search("anything") == []
    build(["", "...", "!!"], tmp_path / "nothing.idx")
    with Index(tmp_path / "nothing.idx") as index:
        assert index.search("anything") == [] and index.search("") == []


def test_without_stems(tmp_path):
    build(["running dogs", "the dog runs"], tmp_path / "t.idx", stem=False)
    with Index(tmp_path / "t.idx") as index:
        assert [h.row for h in index.search("dogs")] == [0]
    build(["running dogs", "the dog runs"], tmp_path / "s.idx")
    with Index(tmp_path / "s.idx") as index:
        assert sorted(h.row for h in index.search("dogs")) == [0, 1]


def test_snippets(tmp_path):
    text = "First some words that do not matter at all. Then the connection to the server was lost again, sadly."  # fmt: skip
    build([text], tmp_path / "t.idx")
    with Index(tmp_path / "t.idx") as index:
        assert index.snippet(0, "connected servers") == "...matter at all. Then the [connection] to the [server] was lost again..."  # fmt: skip


def test_a_build_that_fails_leaves_nothing(tmp_path):
    def texts():
        yield from ["one", "two"]
        raise OSError("the disk is full")

    with pytest.raises(OSError, match="full"):
        build(texts(), tmp_path / "t.idx", part=1)
    assert list(tmp_path.iterdir()) == []


def test_not_an_index(tmp_path):
    (tmp_path / "x").write_bytes(b"hello")
    with pytest.raises(ValueError, match="not an index"):
        Index(tmp_path / "x")
