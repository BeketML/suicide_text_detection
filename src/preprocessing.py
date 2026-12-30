"""Text cleaning. Notebook 01 and the API must use the same function, because the model was trained on its output."""

import html
import re
import unicodedata
import warnings

import emoji
from bs4 import BeautifulSoup, MarkupResemblesLocatorWarning

URL_PATTERN = re.compile(r"(https?://\S+|www\.\S+)", flags=re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", flags=re.IGNORECASE)
MENTION_PATTERN = re.compile(r"@\w+")

# Short posts can look like a file name or a URL to Beautiful Soup.
warnings.filterwarnings("ignore", category=MarkupResemblesLocatorWarning)


def clean_text(text: str) -> str:
    """Lowercase the text and remove HTML, URLs, emails, mentions, digits and special characters."""
    text = html.unescape(str(text))
    text = unicodedata.normalize("NFKC", text)
    text = emoji.demojize(text)
    text = text.lower()
    # The HTML step below removes these placeholders again. This is how the training data was made, so keep it.
    text = URL_PATTERN.sub(" <url> ", text)
    text = EMAIL_PATTERN.sub(" <email> ", text)
    text = MENTION_PATTERN.sub(" <user> ", text)
    text = re.sub(r"\d+", "", text)
    text = BeautifulSoup(text, "html.parser").get_text()
    text = re.sub(r"[^\w\s.,!?…\-–—]", " ", text)
    text = text.replace("_", "")
    return re.sub(r"\s+", " ", text).strip()
