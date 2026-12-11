"""Text preparation shared by the training scripts and the app."""

import csv
import html
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPLIT_FILE = ROOT / "data" / "sms_splits.csv"
RAW_FILE = ROOT / "data" / "raw" / "Dataset_5971.csv"
LABELS = ("ham", "spam", "smishing")

EMAIL = re.compile(r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b", re.I)
WEB_LINK = re.compile(
    r"(?:https?://|www\.)[^\s<>]+|"
    r"\b(?:[a-z0-9-]+\.)+(?:com|co\.uk|org|net|info|io|me|biz|uk)(?![\w.])(?:/[^\s<>]*)?",
    re.I,
)
PHONE = re.compile(r"(?<!\w)(?:\+?\d[() .-]*){8,}\d(?!\w)")
LONG_NUMBER = re.compile(r"\b\d{5,}\b")


def normalize_sms(text: str) -> str:
    """Retain contact-method signals without reusing addresses or long identifiers."""
    text = unicodedata.normalize("NFKC", html.unescape(text))
    text = EMAIL.sub(" [email address] ", text)
    text = WEB_LINK.sub(" [web link] ", text)
    text = PHONE.sub(" [phone number] ", text)
    text = LONG_NUMBER.sub(" [number] ", text)
    return " ".join(text.split())


def template_key(text: str) -> str:
    """Collapse spelling case and number-only variations before splitting."""
    text = re.sub(r"\d+", " number ", text.casefold())
    return " ".join(re.findall(r"\w+", text))


def read_split(name: str, path: Path = SPLIT_FILE) -> list[dict[str, str]]:
    """Read a named set from the frozen, prepared split."""
    with path.open(encoding="utf-8", newline="") as handle:
        return [row for row in csv.DictReader(handle) if row["split"] == name]
