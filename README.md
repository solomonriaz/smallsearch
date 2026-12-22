# smallsearch

[![tests](https://github.com/solomonriaz/smallsearch/actions/workflows/tests.yml/badge.svg)](https://github.com/solomonriaz/smallsearch/actions/workflows/tests.yml)

Full-text search for big tables of text: BM25 ranking, phrases, and an index on disk that is built in parts. In half a million rows, a question of two words takes 0.79 ms, where reading every row takes 97 ms. Built in parts of 50,000 rows, the index needs 344 MB of memory instead of 1,330 MB.

```python
from smallsearch import Index, build

rows = [
    "Return a new list containing all items from the iterable in ascending order.",
    "Open the file and return a corresponding file object.",
    "Connected sockets can send and receive data.",
    "The socket must be connected to a remote socket.",
    "Sort the list in place, using only < comparisons between items.",
]
build(rows, "docs.idx")
with Index("docs.idx") as index:
    for question in ["sorting lists", '"remote socket"', "socket -remote"]:
        for hit in index.search(question, k=2):
            print(f"{question:16} {hit.score:.2f}  {index.snippet(hit.row, question)}")
```

```
sorting lists    2.22  [Sort] the [list] in place, using only < comparisons between items
sorting lists    0.76  Return a new [list] containing all items from the iterable in ascending...
"remote socket"  2.65  The [socket] must be connected to a [remote] [socket]
socket -remote   0.98  Connected [sockets] can send and receive data
```

"sorting lists" finds "Sort the list", because both come down to the same stems. Words in quotes have to stand together, and `-remote` leaves out rows with that word.

## Inspired by Hugging Face

Hugging Face's dataset viewer can search the text of a dataset ([Search text in a dataset](https://huggingface.co/docs/dataset-viewer/search)). It uses the full-text search of DuckDB, with BM25 ranking and the Porter stemmer for English, and for a dataset over 5 GB it indexes the first 5 GB. I wanted to build such a search from its parts: the stemmer, the postings, the ranking, and an index that is built in parts, so that its memory does not grow with the table. This is an independent project. It is not affiliated with Hugging Face or with DuckDB.

## How it works

- **Words.** A text is cut into words (`\w+`) in lower case. English words get their stem by the rules of [Porter's paper](https://doi.org/10.1108/eb046814) (1980), so connected, connecting and connection all become connect. Words with other letters stay as they are. I compared the stemmer with the version of NLTK that follows the paper, on all 234,454 words of a dictionary. They agree except on 8 words of one or two letters: here such words stay as they are, and NLTK changes some of them (as becomes a).
- **Postings.** For each word, the index keeps the rows that contain it (as gaps between row numbers), how often the word is in each row, and at which places. They are compressed with zlib.
- **Built in parts.** `part` rows at a time become postings in memory, which are written to a temporary file sorted by word. At the end, all parts are merged word by word with a heap. The rows of a later part come after those of an earlier one, so the postings of a word are joined end to end.
- **BM25.** A question reads only the postings of its own words. Each row gets the BM25 score with k1 = 1.2 and b = 0.75, and the weight of a word is ln(1 + (N - n + 0.5) / (n + 0.5)), where N is the number of rows and n the number of rows with the word ([Robertson and Zaragoza, 2009](https://doi.org/10.1561/1500000019)). Rows with the same score keep the order of the table.
- **Phrases.** Each place of a word becomes one number, row times 2^32 plus place, moved back by the place of the word in the phrase. Where these numbers of all words meet, the row has the phrase. numpy finds this for all rows at once.
- **Rows and snippets.** The texts are stored in compressed blocks of 256 rows, so `row(i)` and `snippet` read only one block.
- **One file.** Everything is in one file, which is written under another name first and renamed when it is complete.

## Results

From `results.json`, written by `python benchmark.py` (about 25 seconds).

**Quality.** The table has the 5,474 docstrings of Python's library with 8 words or more. A question is three words of one row that are not common, and the right answer is that row. With other forms, each word is replaced by another form of it that the table uses, found by its ending: "decorator enabled worker". There are 1,000 questions of each kind.

| Ranking | Same words: found first | in the top 10 | mean reciprocal rank | Other forms: found first | in the top 10 | mean reciprocal rank |
| --- | --- | --- | --- | --- | --- | --- |
| smallsearch (BM25 with stems) | 0.788 | 0.964 | 0.856 | 0.606 | 0.888 | 0.71 |
| BM25 without stems | 0.837 | 0.969 | 0.89 | 0.019 | 0.077 | 0.037 |
| tf-idf, no length | 0.094 | 0.696 | 0.259 | 0.055 | 0.52 | 0.184 |
| matching words | 0.746 | 0.984 | 0.843 | 0.553 | 0.912 | 0.683 |
| all words, table order | 0.733 | 0.931 | 0.816 | 0.497 | 0.676 | 0.568 |

Tf-idf without length counts each word in each row and weighs it by how rare it is, without regard to how long the row is. Matching words counts how many of the words a row has, and all words, table order keeps the rows with all words in the order of the table. I ran the same comparison once more with other questions: the numbers moved by 0.05 or less, and the order of the rankings stayed the same.

**Size and speed.** 500,000 rows, each a sentence of a docstring (45.9 MB of text). The index with all rows takes 38.8 MB.

| Building | Seconds | MB of memory at most |
| --- | --- | --- |
| parts of 50,000 rows | 13.6 | 344 |
| all 500,000 rows at once | 13.3 | 1,330 |

| Question | ms, median | ms, 95th percentile |
| --- | --- | --- |
| one word | 0.43 | 1.89 |
| two words | 0.79 | 2.29 |
| three words | 1.42 | 2.94 |
| a phrase | 1.3 | 4.73 |

Reading every row and checking for both words takes 97 ms per question, without any ranking.

## Where it fails

- **Stems cost when the words are right.** With the same words, BM25 without stems finds the row first more often (0.837 against 0.788). Stems join words that only look alike: general, generate and generous all become gener. With other forms of the words, BM25 without stems finds almost nothing (0.019).
- **BM25 is not always first.** Counting matching words puts the right row into the top 10 more often (0.984 and 0.912). BM25 can rank a short row with two rare words above a long row that has all three.
- **Made-up questions.** The questions come from the rows themselves, and the other forms come from word endings. Real people ask in other words, so the numbers above say little about real use.
- **Memory while building** is more than the parts. With parts of 50,000 rows it was still 344 MB, because the benchmark keeps all texts in memory as well.
- **A list of scores for every row.** Each question fills an array with one number per row, which grows with the table.
- **No updates.** New rows mean building the index again.

## Run it

```
git clone https://github.com/solomonriaz/smallsearch
cd smallsearch
pip install -e ".[dev]"
pytest
python benchmark.py
```

## Limitations

- Stems only for English. Other languages are cut into words but not stemmed.
- All words of the index are held in memory while it is open.
- A row is one text. For a table with several columns, join them into one text per row.

## License

MIT, for the code in this repository.
