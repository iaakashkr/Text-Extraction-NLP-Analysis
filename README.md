# Text Extraction & NLP Analysis

Scrapes articles from a list of URLs and computes sentiment, readability, and linguistic complexity metrics for each one. **147 articles processed.**

Built as a text-analysis assignment for Blackcoffer.

## Pipeline

```
Input.xlsx (URLs)
      ↓
  scrape article  ──→  articles/*.txt
      ↓
  clean + tokenise (stopword removal)
      ↓
  compute 13 metrics
      ↓
  Output.xlsx
```

Only the **title and body paragraphs** are extracted — headers, footers, and navigation are excluded, so metrics aren't polluted by boilerplate.

The script is **resumable**: if `Output.xlsx` already exists, it picks up where it left off instead of re-scraping everything. Useful when a run of 147 URLs hits a timeout partway through.

## Metrics computed

**Sentiment** — scored against the positive/negative word lists in `MasterDictionary/`

| Metric | Description |
|---|---|
| Positive Score | Count of matched positive words |
| Negative Score | Count of matched negative words |
| Polarity Score | Sentiment direction, −1 to +1 |
| Subjectivity Score | Opinion vs. fact ratio |

**Readability** — Gunning Fog index and its components

| Metric | Description |
|---|---|
| Average Sentence Length | Words per sentence |
| Percentage of Complex Words | Words with 3+ syllables |
| Fog Index | Approximate years of education needed to read the text |

**Other text metrics** — Complex Word Count, Word Count, Syllables per Word, Personal Pronouns, Average Word Length

## Project structure

```
├── main.py               # Full pipeline — scraper + analysis
├── Input.xlsx            # Source URLs
├── Output.xlsx           # Generated metrics
├── articles/             # Scraped article text (147 files)
├── StopWords/            # Stopword lists
├── MasterDictionary/     # Positive & negative word lists
└── requirements.txt
```

## Tech Stack

`Python` · `BeautifulSoup4` · `NLTK` · `textstat` · `pandas` · `openpyxl` · `requests`

## Running it

```bash
pip install -r requirements.txt
python main.py
```

**Requirements:** `Input.xlsx` must be in the same folder as `main.py`, and both `StopWords/` and `MasterDictionary/` must contain their `.txt` files.

## Implementation notes

- Stopwords are applied before sentiment scoring so filler words don't skew the counts
- Sentiment uses a **dictionary-based approach**, not a model — fast and fully interpretable, but blind to negation and sarcasm. A transformer would catch more nuance at the cost of explainability; the assignment specified the dictionary method.
- Structured logging throughout, with verbose debug output for the first 5 articles
- Self-contained in a single `.py` file, as the assignment required

---

*Built by [Akash Kumar](https://github.com/iaakashkr) — Data Scientist, Bengaluru*
