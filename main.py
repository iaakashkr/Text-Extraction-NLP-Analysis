# assignment.py

import os
import re
import glob
import requests
import nltk
import textstat
import pandas as pd
from bs4 import BeautifulSoup
from nltk.tokenize import word_tokenize, sent_tokenize
import logging

# ----------------- Logger -----------------
def get_logger():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler()]
    )
    return logging.getLogger("AssignmentLogger")

logger = get_logger()

# ----------------- Scraper -----------------
def fetch_article(url):
    """Fetch article text from the given URL (title + paragraphs)."""
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, 'html.parser')

        title_tag = soup.find('h1')
        title = title_tag.get_text(strip=True) if title_tag else ""

        paragraphs = soup.find_all('p')
        text = title + "\n" + "\n".join([p.get_text(strip=True) for p in paragraphs]) if paragraphs else title

        return text
    except requests.exceptions.RequestException as e:
        logger.error(f"Request failed for URL: {url}, Error: {e}")
        return ""
    except Exception as e:
        logger.error(f"Unexpected error for URL: {url}, Error: {e}")
        return ""

# ----------------- NLP Utils -----------------
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")
try:
    nltk.data.find("tokenizers/punkt_tab/english")
except LookupError:
    nltk.download("punkt_tab")
nltk.download("stopwords", quiet=True)

def _clean_token(t):
    t = t.strip().lower()
    return re.sub(r'[^a-z]', '', t)

def load_stopwords(folder="StopWords"):
    sw = set()
    try:
        for file in glob.glob(os.path.join(folder, "*.txt")):
            with open(file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith((';', '#')):
                        continue
                    for token in line.split():
                        t = _clean_token(token)
                        if t:
                            sw.add(t)
        logger.info(f"Loaded {len(sw)} stopword tokens from {folder}")
    except Exception as e:
        logger.error(f"Error loading stopwords: {e}")
    return sw

def load_dictionary(file_path):
    words = set()
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith((';', '#')):
                    continue
                t = _clean_token(line)
                if t:
                    words.add(t)
        logger.info(f"Loaded {len(words)} tokens from {file_path}")
    except Exception as e:
        logger.error(f"Error loading dictionary {file_path}: {e}")
    return words

def syllables_in_word(word):
    w = re.sub(r'[^a-z]', '', word.lower())
    if not w:
        return 0
    try:
        n = textstat.syllable_count(w)
        if n > 0:
            return n
    except Exception:
        pass
    vowels = "aeiou"
    count = 0
    prev_vowel = False
    for ch in w:
        if ch in vowels and not prev_vowel:
            count += 1
            prev_vowel = True
        else:
            prev_vowel = False
    if w.endswith("e") and not w.endswith("le") and count > 1:
        count -= 1
    if w.endswith(("es", "ed")) and count > 1:
        count -= 1
    if w.endswith("le") and len(w) > 2 and w[-3] not in vowels:
        count += 1
    return max(count, 1)

def clean_text(text):
    if text is None:
        return ""
    return re.sub(r'\s+', ' ', text).strip()

def compute_metrics(text, stop_words, positive_words, negative_words, debug=False):
    if not text:
        if debug:
            logger.info("Empty text passed to compute_metrics")
        return _zero_metrics()

    original_text = str(text)
    text_for_tokens = re.sub(r'[^a-zA-Z\s]', ' ', original_text).lower()
    tokens = [t for t in word_tokenize(text_for_tokens) if t.strip()]
    words = [w for w in tokens if w not in stop_words]
    sentences = sent_tokenize(clean_text(original_text))

    if debug:
        logger.info(f"Chars: {len(original_text)}, Tokens: {len(tokens)}, Words: {len(words)}, Sentences: {len(sentences)}")

    # Sentiment
    pos_score = sum(1 for w in words if w in positive_words)
    neg_score = sum(1 for w in words if w in negative_words)
    denom = pos_score + neg_score + 1e-6
    polarity_score = (pos_score - neg_score) / denom
    subjectivity_score = (pos_score + neg_score) / (len(words) + 1e-6) if words else 0.0

    # Readability
    word_count = len(words)
    sentence_count = len(sentences) or 1
    avg_sentence_length = word_count / sentence_count

    syllable_counts = [syllables_in_word(w) for w in words]
    complex_word_count = sum(1 for s in syllable_counts if s > 2)
    percentage_complex_words = complex_word_count / word_count if word_count else 0.0
    fog_index = 0.4 * (avg_sentence_length + percentage_complex_words)
    syllables_per_word = sum(syllable_counts) / word_count if word_count else 0.0

    # Personal pronouns
    pronouns_set = {"i", "we", "my", "ours", "us"}
    orig_tokens = word_tokenize(original_text)
    personal_pronouns = sum(1 for t in orig_tokens if t.lower() in pronouns_set and t != "US")

    avg_word_length = sum(len(w) for w in words) / word_count if word_count else 0.0

    return {
        "POSITIVE SCORE": pos_score,
        "NEGATIVE SCORE": neg_score,
        "POLARITY SCORE": round(polarity_score, 6),
        "SUBJECTIVITY SCORE": round(subjectivity_score, 6),
        "AVG SENTENCE LENGTH": round(avg_sentence_length, 6),
        "PERCENTAGE OF COMPLEX WORDS": round(percentage_complex_words, 6),
        "FOG INDEX": round(fog_index, 6),
        "AVG NUMBER OF WORDS PER SENTENCE": round(avg_sentence_length, 6),
        "COMPLEX WORD COUNT": complex_word_count,
        "WORD COUNT": word_count,
        "SYLLABLE PER WORD": round(syllables_per_word, 6),
        "PERSONAL PRONOUNS": personal_pronouns,
        "AVG WORD LENGTH": round(avg_word_length, 6)
    }

def _zero_metrics():
    return {k: 0 for k in ["POSITIVE SCORE","NEGATIVE SCORE","POLARITY SCORE",
                           "SUBJECTIVITY SCORE","AVG SENTENCE LENGTH","PERCENTAGE OF COMPLEX WORDS",
                           "FOG INDEX","AVG NUMBER OF WORDS PER SENTENCE","COMPLEX WORD COUNT",
                           "WORD COUNT","SYLLABLE PER WORD","PERSONAL PRONOUNS","AVG WORD LENGTH"]}

# ----------------- Main -----------------
def main():
    os.makedirs("articles", exist_ok=True)

    # Load input
    input_file = "Input.xlsx"
    df_urls = pd.read_excel(input_file)

    # Load resources
    stop_words = load_stopwords()
    positive_words = load_dictionary("MasterDictionary/positive-words.txt")
    negative_words = load_dictionary("MasterDictionary/negative-words.txt")

    # Resume if Output.xlsx exists
    output_rows = []
    output_file = "Output.xlsx"
    if os.path.exists(output_file):
        df_existing = pd.read_excel(output_file)
        output_rows = df_existing.to_dict(orient="records")
        processed_urls = set(df_existing["URL_ID"].astype(str))
    else:
        processed_urls = set()

    for idx, row in df_urls.iterrows():
        url_id = str(row['URL_ID'])
        url = row['URL']

        if url_id in processed_urls:
            logger.info(f"Skipping already processed URL_ID: {url_id}")
            continue

        logger.info(f"Processing URL_ID: {url_id}")

        article_text = fetch_article(url)
        if not article_text:
            logger.warning(f"No article text for {url_id}")
            continue

        with open(f"articles/{url_id}.txt", "w", encoding="utf-8") as f:
            f.write(article_text)

        debug_flag = idx < 5
        metrics = compute_metrics(article_text, stop_words, positive_words, negative_words, debug=debug_flag)

        output_row = {"URL_ID": url_id, "URL": url}
        output_row.update(metrics)
        output_rows.append(output_row)

    df_output = pd.DataFrame(output_rows)
    columns_order = [
        "URL_ID", "URL", "POSITIVE SCORE", "NEGATIVE SCORE", "POLARITY SCORE",
        "SUBJECTIVITY SCORE", "AVG SENTENCE LENGTH", "PERCENTAGE OF COMPLEX WORDS",
        "FOG INDEX", "AVG NUMBER OF WORDS PER SENTENCE", "COMPLEX WORD COUNT",
        "WORD COUNT", "SYLLABLE PER WORD", "PERSONAL PRONOUNS", "AVG WORD LENGTH"
    ]
    df_output = df_output[columns_order]
    df_output.to_excel(output_file, index=False)
    logger.info("Processing complete! Output.xlsx generated successfully!")

if __name__ == "__main__":
    main()
