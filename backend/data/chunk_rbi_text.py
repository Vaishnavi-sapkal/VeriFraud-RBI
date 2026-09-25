"""Chunk extracted RBI directions while retaining useful citation context."""

import json
from pathlib import Path
import re


DATA_DIR = Path(__file__).resolve().parent
SOURCE_TEXT = DATA_DIR / "rbi_fraud_directions_2026.txt"
OUTPUT_JSONL = DATA_DIR / "rbi_fraud_chunks.jsonl"
MIN_WORDS = 300
MAX_WORDS = 500
# These chapters cover early detection, red flagging, and reporting—the material
# needed for transfer/structuring and mule-account cash-out retrieval.
RELEVANT_CHAPTERS = ("Chapter III", "Chapter IV", "Chapter V", "Chapter VI")

CHAPTER_RE = re.compile(r"^Chapter\s+[IVXLC]+\b.*", re.IGNORECASE)
SECTION_RE = re.compile(r"^[A-Z]\.\s+.+")
PAGE_RE = re.compile(r"^--- PAGE (\d+) ---$")
PARAGRAPH_RE = re.compile(r"^(\d+)\.\s+")


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


def paragraphs(text: str) -> list[str]:
    """Join wrapped PDF lines, preserving page and chapter/section markers."""
    blocks: list[str] = []
    body: list[str] = []
    current_page = 0

    def flush_body() -> None:
        if body:
            blocks.append(re.sub(r"\s+", " ", " ".join(body)).strip())
            body.clear()

    for raw_line in text.splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line:
            continue
        page_match = PAGE_RE.match(line)
        if page_match:
            flush_body()
            current_page = int(page_match.group(1))
            # Pages 1-2 are the table of contents, not source guidance.
            if current_page >= 3:
                blocks.append(line)
            continue
        if current_page < 3:
            continue
        if CHAPTER_RE.match(line) or SECTION_RE.match(line):
            flush_body()
            blocks.append(line)
        # Ignore repeated running titles and printed page numbers.
        elif line.startswith("RBI (CBs - Fraud Risk Management)") or line.isdigit():
            flush_body()
        else:
            body.append(line)
    flush_body()
    return blocks


def split_long_block(block: str) -> list[str]:
    """Split an unusually long paragraph by sentences, then words as a fallback."""
    sentences = re.split(r"(?<=[.!?])\s+", block)
    pieces: list[str] = []
    current: list[str] = []
    current_words = 0
    for sentence in sentences:
        sentence_words = word_count(sentence)
        if current and current_words + sentence_words > MAX_WORDS:
            pieces.append(" ".join(current))
            current, current_words = [], 0
        if sentence_words > MAX_WORDS:
            words = sentence.split()
            pieces.extend(" ".join(words[index : index + MAX_WORDS]) for index in range(0, len(words), MAX_WORDS))
        else:
            current.append(sentence)
            current_words += sentence_words
    if current:
        pieces.append(" ".join(current))
    return pieces


def chunk_document(text: str) -> list[dict[str, object]]:
    """Return relevant 300-500 word chunks, labelled with RBI headings."""
    chapter = "Introduction"
    section = ""
    paragraph = ""
    page = 1
    include_current_chapter = False
    chunks: list[dict[str, object]] = []
    current: list[str] = []
    current_words = 0
    chunk_paragraph = ""

    def flush() -> None:
        nonlocal current, current_words, chunk_paragraph
        if not current:
            return
        heading = " — ".join(part for part in (chapter, section) if part)
        citation = f"{heading}{f', Para {chunk_paragraph}' if chunk_paragraph else ''} (page {page})"
        body = "\n\n".join(current)
        chunks.append(
            {
                "chunk_id": f"rbi-{len(chunks) + 1:03d}",
                "citation": citation,
                "chapter": chapter,
                "section": section,
                "page": page,
                "word_count": word_count(body),
                "text": f"{heading}\n\n{body}",
            }
        )
        current, current_words, chunk_paragraph = [], 0, ""

    for block in paragraphs(text):
        page_match = PAGE_RE.match(block)
        if page_match:
            page = int(page_match.group(1))
            continue
        if CHAPTER_RE.match(block):
            if current_words >= MIN_WORDS:
                flush()
            elif current:
                current.append(block)
                current_words += word_count(block)
            chapter, section, paragraph = block, "", ""
            include_current_chapter = chapter.startswith(RELEVANT_CHAPTERS)
            continue
        if SECTION_RE.match(block):
            if current_words >= MIN_WORDS:
                flush()
            elif current:
                current.append(block)
                current_words += word_count(block)
            section, paragraph = block, ""
            continue

        if not include_current_chapter:
            continue

        paragraph_match = PARAGRAPH_RE.match(block)
        if paragraph_match:
            paragraph = paragraph_match.group(1)

        for piece in split_long_block(block):
            piece_words = word_count(piece)
            if current and current_words + piece_words > MAX_WORDS:
                flush()
            if not current:
                chunk_paragraph = paragraph
            current.append(piece)
            current_words += piece_words
            if current_words >= MIN_WORDS:
                flush()
    flush()
    return chunks


def main() -> None:
    if not SOURCE_TEXT.is_file():
        raise FileNotFoundError(f"Run extract_rbi_pdf.py first: {SOURCE_TEXT}")

    chunks = chunk_document(SOURCE_TEXT.read_text(encoding="utf-8"))
    with OUTPUT_JSONL.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print(f"Created {len(chunks)} chunks at {OUTPUT_JSONL}")
    for chunk in chunks[:3]:
        print(f"{chunk['chunk_id']}: {chunk['citation']} ({chunk['word_count']} words)")


if __name__ == "__main__":
    main()
