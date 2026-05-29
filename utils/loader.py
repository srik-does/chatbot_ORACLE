"""
loader.py
=========
Document loading and chunking logic for Oracle.

Supports three input types:
    * Raw text  -> load_text()
    * PDF files -> load_pdf()
    * Web links -> load_url()

Each loader returns a clean text string. ``chunk_text`` then splits that
text into overlapping word-based chunks that are small enough to embed and
retrieve effectively.
"""

import re

import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader


# --------------------------------------------------------------------------- #
#  Loaders
# --------------------------------------------------------------------------- #
def load_pdf(file_obj):
    """
    Extract text from a PDF.

    Parameters
    ----------
    file_obj : str | path-like | file-like
        A path to a PDF file, or a file-like object (e.g. the object
        returned by ``st.file_uploader``).

    Returns
    -------
    str
        The concatenated, cleaned text of every page.
    """
    reader = PdfReader(file_obj)
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return _clean_text("\n".join(pages))


def load_url(url, timeout=20):
    """
    Download a web page and extract its readable text.

    Parameters
    ----------
    url : str
        The web address to fetch.
    timeout : int
        Seconds to wait before giving up on the request.

    Returns
    -------
    str
        Cleaned page text with scripts, styles and chrome removed.
    """
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (compatible; OracleRAG/1.0; "
            "+https://github.com/your-name/oracle-rag-app)"
        )
    }
    resp = requests.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "noscript", "header",
                     "footer", "nav", "form", "aside"]):
        tag.decompose()

    text = soup.get_text(separator="\n")
    return _clean_text(text)


def load_text(raw_text):
    """Clean and return a raw text string pasted by the user."""
    return _clean_text(raw_text or "")


# --------------------------------------------------------------------------- #
#  Cleaning + chunking
# --------------------------------------------------------------------------- #
def _clean_text(text):
    """Collapse excessive whitespace and tidy up the text."""
    text = text.replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)   # at most one blank line
    text = re.sub(r"[ \t]{2,}", " ", text)   # collapse runs of spaces
    return text.strip()


def chunk_text(text, chunk_size=220, overlap=40):
    """
    Split text into overlapping, word-based chunks.

    Parameters
    ----------
    text : str
        The text to split.
    chunk_size : int
        Approximate number of *words* per chunk.
    overlap : int
        Number of words shared between consecutive chunks. Overlap keeps
        sentences that straddle a boundary retrievable from both chunks.

    Returns
    -------
    list[str]
        The list of chunks (empty if ``text`` is empty).
    """
    text = (text or "").strip()
    if not text:
        return []

    words = text.split()
    if chunk_size <= 0 or len(words) <= chunk_size:
        return [" ".join(words)]

    overlap = max(0, min(overlap, chunk_size - 1))
    step = chunk_size - overlap

    chunks = []
    for start in range(0, len(words), step):
        window = words[start:start + chunk_size]
        if window:
            chunks.append(" ".join(window))
        if start + chunk_size >= len(words):
            break
    return chunks
