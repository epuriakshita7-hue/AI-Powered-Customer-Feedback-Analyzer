"""
Pre-processing and Natural Language Processing Module
AI-Powered Customer Feedback Analyzer

This module provides text cleaning, tokenization, lemmatization, and
stopword filtering tailored for customer feedback text. Crucially, it preserves
sentiment-carrying negations (e.g., 'not', 'no', 'never', 'hardly') to prevent
loss of critical sentiment information during preprocessing.
"""

import re
import string
from typing import List, Union
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Ensure required NLTK resources are available
for resource in ['punkt', 'stopwords', 'wordnet']:
    try:
        nltk.download(resource, quiet=True)
    except Exception:
        pass

# Initialize Lemmatizer
try:
    lemmatizer = WordNetLemmatizer()
except Exception:
    lemmatizer = None

# Build a curated stopword set that preserves negations and sentiment modifiers
_STANDARD_STOPWORDS = set(stopwords.words('english'))
_PRESERVED_WORDS = {
    'not', 'no', 'nor', 'never', 'neither', 'hardly', 'scarcely', 'barely',
    'cannot', "n't", 'without', 'against', 'too', 'very', 'few', 'little',
    'more', 'most', 'only', 'same', 'so', 'than'
}
CUSTOM_STOPWORDS = _STANDARD_STOPWORDS - _PRESERVED_WORDS


def clean_text(text: Union[str, float, None], lemmatize: bool = True) -> str:
    """
    Cleans and normalizes customer feedback text.

    Steps:
    1. Type validation and lowercase conversion.
    2. URL, email, and HTML tag removal.
    3. Contraction expansion (e.g., won't -> will not, can't -> cannot).
    4. Punctuation and non-alphanumeric character removal (preserving whitespace).
    5. Tokenization and whitespace normalization.
    6. Custom stopword filtering (preserving negation words).
    7. WordNet lemmatization.

    Parameters:
    ----------
    text : str
        Raw customer feedback text.
    lemmatize : bool, default=True
        Whether to apply lemmatization to extracted tokens.

    Returns:
    -------
    str : Cleaned, normalized text ready for vectorization.
    """
    if text is None or not isinstance(text, str):
        return ""

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)

    # Remove email addresses
    text = re.sub(r'\S+@\S+', ' ', text)

    # Remove HTML tags
    text = re.sub(r'<.*?>', ' ', text)

    # Expand common English contractions
    contractions = {
        r"won\'t": "will not",
        r"can\'t": "cannot",
        r"n\'t": " not",
        r"\'re": " are",
        r"\'s": " is",
        r"\'d": " would",
        r"\'ll": " will",
        r"\'t": " not",
        r"\'ve": " have",
        r"\'m": " am",
    }
    for contraction, expansion in contractions.items():
        text = re.sub(contraction, expansion, text)

    # Replace punctuation and special characters with space
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)

    # Tokenize by whitespace
    tokens = text.split()

    # Filter stopwords (while keeping negations) and filter single-letter characters
    filtered_tokens = []
    for token in tokens:
        if token not in CUSTOM_STOPWORDS and len(token) > 1:
            if lemmatize and lemmatizer is not None:
                try:
                    token = lemmatizer.lemmatize(token)
                except Exception:
                    pass
            filtered_tokens.append(token)

    return " ".join(filtered_tokens)


def clean_text_series(series, lemmatize: bool = True):
    """
    Applies clean_text across a pandas Series.
    """
    return series.astype(str).apply(lambda x: clean_text(x, lemmatize=lemmatize))
