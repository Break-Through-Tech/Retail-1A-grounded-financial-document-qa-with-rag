"""Cut extracted filings into passages ("cards") that carry their own metadata.

Input: the JSON that src/ingest/extract.py writes for each filing.
Output: one dict per passage, using the same base fields as docs/chunk_format.md
(chunk_id, doc_name, page_num, section, text, company, doc_type, doc_period,
doc_link) plus:

  content_type  "text" or "table"
  caption       table title, e.g. "Consolidated Statement of Cash Flows" (tables only)
  units         "millions", "thousands" or "billions" when the table says so
  embed_text    a short header (company, type, period, section, page) + text,
                meant for embedding models; cite with text and page_num

Rules:
  - a passage never crosses a page, so every passage cites exactly one page
  - text passages are about 250 words with a 40-word overlap
  - tables are never cut mid-row; a long table is split into pieces and each
    piece repeats the header row
  - the same input always gives the same passages and the same IDs
"""

import re

TEXT_WORDS = 250
TEXT_OVERLAP = 40
TABLE_WORDS = 250

HEADING = re.compile(
    r"^(item\s+\d+[a-z]?\b.*"
    r"|note\s+\d+\b.*"
    r"|consolidated\s+(statements?|balance\s+sheets?)\b.*"
    r"|part\s+[ivx]+\b.*)$",
    re.I,
)
UNITS = re.compile(r"\b(?:in\s+)?(millions|thousands|billions)\b", re.I)


def is_heading(line):
    return len(line) <= 100 and HEADING.match(line.strip()) is not None


def find_units(*texts):
    """First "millions / thousands / billions" mention in the table area."""
    for t in texts:
        m = UNITS.search(t or "")
        if m:
            return m.group(1).lower()
    return ""


def word_windows(words, size, overlap):
    if not words:
        return []
    step = size - overlap
    out = []
    for start in range(0, len(words), step):
        out.append(words[start:start + size])
        if start + size >= len(words):
            break
    return out


def split_table(rows, max_words=TABLE_WORDS):
    """Split a table into pieces of whole rows; every piece after the first repeats the header."""
    if not rows:
        return []
    header, body = rows[0], rows[1:]
    pieces, current, count = [], [header], len(" ".join(header).split())
    header_words = count
    for row in body:
        n = len(" ".join(row).split())
        if len(current) > 1 and count + n > max_words:
            pieces.append(current)
            current, count = [header], header_words
        current.append(row)
        count += n
    pieces.append(current)
    return pieces


def rows_to_text(rows):
    """Plain-text table: one row per line, cells separated by " | "."""
    return "\n".join(" | ".join(c for c in r) for r in rows)


def card(doc, page_num, n, section, content_type, text, **extra):
    head = " | ".join(str(x) for x in [
        doc.get("company"), doc.get("doc_type"), doc.get("doc_period"),
        section or "no section", f"page {page_num}",
    ])
    if extra.get("caption"):
        head += f" | {extra['caption']}"
    if extra.get("units"):
        head += f" | in {extra['units']}"
    return {
        "chunk_id": f"{doc['doc_name']}_p{page_num}_{n}",
        "doc_name": doc["doc_name"],
        "page_num": page_num,
        "section": section,
        "text": text,
        "company": doc.get("company"),
        "doc_type": doc.get("doc_type"),
        "doc_period": doc.get("doc_period"),
        "doc_link": doc.get("doc_link", ""),
        "content_type": content_type,
        "caption": extra.get("caption", ""),
        "units": extra.get("units", ""),
        "embed_text": head + "\n" + text,
    }


def chunk_document(doc, text_words=TEXT_WORDS, overlap=TEXT_OVERLAP, table_words=TABLE_WORDS):
    """All passages for one extracted filing, in page order."""
    cards = []
    section = ""
    for page in doc["pages"]:
        page_num = page["page_num"]
        n = 0

        # Text: split at headings so each passage has one section, then window by words.
        blocks = []  # (section, words)
        current = []
        for line in page["text"].splitlines():
            if is_heading(line):
                if current:
                    blocks.append((section, current))
                    current = []
                section = line.strip()
            current.extend(line.split())
        if current:
            blocks.append((section, current))

        for sec, words in blocks:
            for window in word_windows(words, text_words, overlap):
                cards.append(card(doc, page_num, n, sec, "text", " ".join(window)))
                n += 1

        # Tables: whole rows only, header repeated on every piece.
        for table in page["tables"]:
            units = find_units(table.get("caption", ""), rows_to_text(table["rows"][:3]), page["text"])
            for piece in split_table(table["rows"], table_words):
                cards.append(card(
                    doc, page_num, n, section, "table", rows_to_text(piece),
                    caption=table.get("caption", ""), units=units,
                ))
                n += 1
    return cards
