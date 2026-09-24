"""Extract page-level text from the RBI fraud directions PDF."""

from pathlib import Path
import re
import sys

import pdfplumber


# Windows terminals may use cp1252 while RBI PDFs contain Unicode characters.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")


DATA_DIR = Path(__file__).resolve().parent
SOURCE_PDF = DATA_DIR / "raw" / "rbi_fraud_directions_2026.pdf"
OUTPUT_TEXT = DATA_DIR / "rbi_fraud_directions_2026.txt"
PREVIEW_PAGES = 3


def clean_preview(text: str) -> str:
    """Make PDF line breaks readable in console output without altering output."""
    return re.sub(r"\s+", " ", text).strip()


def extract_pdf(source: Path = SOURCE_PDF, output: Path = OUTPUT_TEXT) -> int:
    """Write extracted text page by page and return the number of pages read."""
    if not source.is_file():
        raise FileNotFoundError(f"RBI PDF not found: {source}")

    page_count = 0
    with pdfplumber.open(source) as pdf, output.open("w", encoding="utf-8") as text_file:
        for page_count, page in enumerate(pdf.pages, start=1):
            raw_text = page.extract_text() or ""
            text_file.write(f"\n\n--- PAGE {page_count} ---\n\n{raw_text}")

            if page_count <= PREVIEW_PAGES:
                print(f"\n--- Preview: page {page_count} ---\n")
                print(clean_preview(raw_text)[:1500])

    print(f"\nExtracted {page_count} pages to {output}")
    return page_count


if __name__ == "__main__":
    extract_pdf()
