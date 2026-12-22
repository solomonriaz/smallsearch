"""Search quality on the docstrings of Python's library, and size, memory and speed for half a million rows.
Writes results.json."""

import ast
import json
import math
import random
import re
import resource
import statistics
import subprocess
import sys
import sysconfig
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from smallsearch import Index, build, words

SKIP = {"test", "tests", "idlelib", "lib2to3", "turtledemo", "site-packages", "__pycache__"}


def docstrings():
    """The docstrings of Python's library with at least 8 words, one row each."""
    root, rows = Path(sysconfig.get_paths()["stdlib"]), []
    for path in sorted(root.rglob("*.py")):
        if SKIP & set(path.relative_to(root).parts):
            continue
        try:
            tree = ast.parse(path.read_bytes())
        except SyntaxError:
            continue
        kinds = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        for node in ast.walk(tree):
            if (
                isinstance(node, kinds)
                and (text := ast.get_docstring(node))
                and len(text.split()) >= 8
            ):
                rows.append(" ".join(text.split()))
    return list(dict.fromkeys(rows))


def forms(rows):
    """Other forms of the same word that the rows use: connect, connected, connection. Found by endings, not
    by the stemmer."""
    seen = Counter(w for row in rows for w in set(re.findall(r"[a-z]+", row.lower())))
    base = {}
    for word in seen:
        root = re.sub(r"(ations?|ions?|ings?|ed|es|s|er|ers|ly)$", "", word)
        if len(root) >= 4:
            base.setdefault(root, []).append(word)
    return {
        w: [o for o in group if o != w] for group in base.values() for w in group if len(group) > 1
    }


def questions(rows, rng, other_forms, count=1000):
    """Known-item questions: three words of a row that are not common. With `other_forms`, each word is
    replaced by another form of it that the table uses."""
    df = Counter(w for row in rows for w in set(re.findall(r"[a-z]+", row.lower())))
    variants = forms(rows) if other_forms else {}
    result = []
    while len(result) < count:
        target = rng.randrange(len(rows))
        good = sorted(
            {
                w
                for w in re.findall(r"[a-z]+", rows[target].lower())
                if len(w) >= 4 and df[w] <= 0.02 * len(rows) and (w in variants or not other_forms)
            }
        )
        if len(good) < 3:
            continue
        chosen = rng.sample(good, 3)
        if other_forms:
            chosen = [rng.choice(variants[w]) for w in chosen]
        result.append((target, " ".join(chosen)))
    return result


def rank_with(index, question, how):
    """The rows in order, for a way of ranking that uses the postings of the index."""
    terms = list(dict.fromkeys(words(question, index.stem)))
    scores = np.zeros(index.rows)
    hits = np.zeros(index.rows)
    for t in terms:
        rows, counts, _, _ = index.postings(t)
        idf = math.log(1 + (index.rows - len(rows) + 0.5) / (len(rows) + 0.5))
        scores[rows] += counts * idf if how == "tf-idf" else 1
        hits[rows] += 1
    if how == "all words":
        scores = (hits == len(terms)).astype(float)
    candidates = np.nonzero(scores > 0)[0]
    return candidates[np.lexsort((candidates, -scores[candidates]))].tolist()


def quality(rows):
    """Success at 1 and at 10, and the mean reciprocal rank, of each way of ranking."""
    with tempfile.TemporaryDirectory() as folder:
        build(rows, Path(folder) / "s.idx")
        build(rows, Path(folder) / "w.idx", stem=False)
        with Index(Path(folder) / "s.idx") as stems, Index(Path(folder) / "w.idx") as plain:
            ways = {
                "smallsearch (BM25 with stems)": lambda q: [h.row for h in stems.search(q, k=1000)],
                "BM25 without stems": lambda q: [h.row for h in plain.search(q, k=1000)],
                "tf-idf, no length": lambda q: rank_with(stems, q, "tf-idf"),
                "matching words": lambda q: rank_with(stems, q, "matching words"),
                "all words, table order": lambda q: rank_with(stems, q, "all words"),
            }
            result = {}
            for name, other in (("same words", False), ("other forms", True)):
                asked = questions(rows, random.Random(1), other)
                part = {}
                for way, rank in ways.items():
                    places = []
                    for target, question in asked:
                        order = rank(question)[:1000]
                        places.append(order.index(target) + 1 if target in order else 0)
                    part[way] = {
                        "found first": round(sum(p == 1 for p in places) / len(places), 3),
                        "in the top 10": round(sum(0 < p <= 10 for p in places) / len(places), 3),
                        "mean reciprocal rank": round(
                            sum(1 / p for p in places if p) / len(places), 3
                        ),
                    }
                result[name] = {"questions": len(asked), "example": asked[0][1], "ways": part}
            return result


def big_table(rows, count, seed=2):
    """`count` rows, each a sentence of a docstring."""
    sentences = [s for row in rows for s in re.split(r"(?<=[.!?])\s+", row) if len(s.split()) >= 4]
    rng = random.Random(seed)
    return [rng.choice(sentences) for _ in range(count)]


CHILD = """
import resource, sys, time, json
sys.path.insert(0, sys.argv[1])
from smallsearch import build
texts = json.load(open(sys.argv[2]))
begin = time.perf_counter()
build(texts, sys.argv[3], part=int(sys.argv[4]))
print(json.dumps({"seconds": time.perf_counter() - begin, "peak": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}))
"""


def scale(rows, count=500_000):
    texts = big_table(rows, count)
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        (folder / "texts.json").write_text(json.dumps(texts))
        before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

        def run(part):
            out = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    CHILD,
                    str(Path.cwd()),
                    str(folder / "texts.json"),
                    str(folder / f"{part}.idx"),
                    str(part),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            return json.loads(out.stdout)

        with ThreadPoolExecutor(2) as pool:
            parts = dict(zip([50_000, count], pool.map(run, [50_000, count])))
        unit = 1 if sys.platform == "darwin" else 1024  # bytes on macOS, KB on Linux
        text_mb = sum(len(t.encode()) for t in texts) / 1e6
        result = {
            "rows": count,
            "MB of text": round(text_mb, 1),
            "MB of the index with the rows": round(
                (folder / f"{count}.idx").stat().st_size / 1e6, 1
            ),
            "built in parts": {
                str(k): {
                    "seconds": round(v["seconds"], 1),
                    "MB of memory at most": round(v["peak"] * unit / 1e6),
                }
                for k, v in parts.items()
            },
        }
        assert before
        rng = random.Random(3)
        with Index(folder / f"{count}.idx") as index:
            asks = {"one word": [], "two words": [], "three words": [], "a phrase": []}
            for _ in range(300):
                row = re.findall(r"[a-z]{4,}", rng.choice(texts).lower())
                if len(row) < 3:
                    continue
                for n, name in ((1, "one word"), (2, "two words"), (3, "three words")):
                    asks[name].append(" ".join(rng.sample(row, n)))
                start = rng.randrange(len(row) - 1)
                asks["a phrase"].append('"' + " ".join(row[start : start + 2]) + '"')
            index.search("warm up")
            times = {}
            for name, qs in asks.items():
                spent = []
                for q in qs:
                    begin = time.perf_counter()
                    index.search(q)
                    spent.append(time.perf_counter() - begin)
                times[name] = {
                    "ms, median": round(1000 * statistics.median(spent), 2),
                    "ms, 95th percentile": round(1000 * sorted(spent)[int(0.95 * len(spent))], 2),
                }
            result["questions"] = times
        lower = [t.lower() for t in texts]
        spent = []
        for q in asks["two words"][:20]:
            begin = time.perf_counter()
            parts_of = q.split()
            [i for i, t in enumerate(lower) if all(p in t for p in parts_of)]
            spent.append(time.perf_counter() - begin)
        result["reading every row, ms per question"] = round(1000 * statistics.median(spent))
    return result


def main():
    rows = docstrings()
    results = {"docstrings": len(rows), "quality": quality(rows), "scale": scale(rows)}
    Path("results.json").write_text(json.dumps(results, indent=1))
    json.dump(results, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
