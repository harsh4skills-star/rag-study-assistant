"""Text cleaning and NLP preprocessing utilities using NLTK and spaCy."""

from __future__ import annotations

import re
import unicodedata
from typing import List

import nltk

try:
    import spacy
except Exception:  # pragma: no cover
    spacy = None

_NLP_MODEL = None
_NLTK_READY = False
_STOP_WORDS_CACHE: set[str] | None = None


def _get_stop_words() -> set[str]:
    global _STOP_WORDS_CACHE
    if _STOP_WORDS_CACHE is not None:
        return _STOP_WORDS_CACHE
    ensure_nltk_resources()
    try:
        from nltk.corpus import stopwords

        _STOP_WORDS_CACHE = set(stopwords.words("english"))
    except Exception:
        _STOP_WORDS_CACHE = {
            "the", "and", "is", "in", "to", "of", "a", "an", "for", "on", "with", "that",
            "this", "as", "by", "are", "was", "were", "be", "or", "from", "at", "it",
        }
    return _STOP_WORDS_CACHE


def ensure_nltk_resources() -> None:
    """Ensure required NLTK tokenizers/stopwords are available locally."""
    global _NLTK_READY
    if _NLTK_READY:
        return
    for resource, path in (
        ("punkt", "tokenizers/punkt"),
        ("punkt_tab", "tokenizers/punkt_tab"),
        ("stopwords", "corpora/stopwords"),
    ):
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.download(resource, quiet=True)
            except Exception:
                pass
    _NLTK_READY = True


def _get_spacy_nlp():
    """Load spaCy English model lazily, falling back to blank('en') if unavailable."""
    global _NLP_MODEL
    if _NLP_MODEL is not None:
        return _NLP_MODEL
    if spacy is None:
        return None
    try:
        _NLP_MODEL = spacy.load("en_core_web_sm")
    except Exception:
        _NLP_MODEL = spacy.blank("en")
        if "sentencizer" not in _NLP_MODEL.pipe_names:
            _NLP_MODEL.add_pipe("sentencizer")
    return _NLP_MODEL


def clean_extracted_text(text: str) -> str:
    """Normalize extracted text while keeping paragraph structure and Unicode intact."""
    if not text:
        return ""
    # Normalize unicode compatibility characters (ligatures, etc.)
    cleaned = unicodedata.normalize("NFKC", text)
    # Remove null bytes and non-printable control characters except newlines/tabs
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", cleaned)
    # Fix line-break hyphenation (e.g. "infor-\nmation" -> "information")
    cleaned = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", cleaned)
    # Normalize Windows/Mac line endings
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse excessive spaces/tabs per line
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    # Collapse 3+ consecutive newlines into 2
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    lines = [line.strip() for line in cleaned.split("\n")]
    return "\n".join(lines).strip()


def split_sentences(text: str) -> List[str]:
    """Split text into sentences using NLTK Punkt with spaCy/regex fallback."""
    if not text or not text.strip():
        return []
    ensure_nltk_resources()
    try:
        sentences = nltk.sent_tokenize(text)
        return [s.strip() for s in sentences if s.strip()]
    except Exception:
        nlp = _get_spacy_nlp()
        if nlp is not None:
            doc = nlp(text)
            return [s.text.strip() for s in doc.sents if s.text.strip()]
        return [s.strip() for s in re.split(r"(?<=[.!?।])\s+", text) if s.strip()]


def extract_keywords(text: str, top_n: int = 12, use_spacy: bool = False) -> List[str]:
    """Extract salient domain keywords/terms for metadata tagging and BM25."""
    if not text:
        return []
    stop_words = _get_stop_words()
    freq: dict[str, int] = {}

    if use_spacy:
        nlp = _get_spacy_nlp()
        if nlp is not None and nlp.has_pipe("tok2vec"):
            doc = nlp(text[:15000])
            for tok in doc:
                if tok.is_stop or tok.is_punct or tok.is_space or len(tok.text) < 3:
                    continue
                if tok.pos_ in {"NOUN", "PROPN", "ADJ"}:
                    lemma = tok.lemma_.lower().strip()
                    if lemma and lemma not in stop_words:
                        freq[lemma] = freq.get(lemma, 0) + 1

    if not freq:
        for token in re.findall(r"[A-Za-z][A-Za-z0-9_\-]{2,}", text.lower()):
            if token not in stop_words:
                freq[token] = freq.get(token, 0) + 1

    ranked = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))
    return [word for word, _ in ranked[:top_n]]
