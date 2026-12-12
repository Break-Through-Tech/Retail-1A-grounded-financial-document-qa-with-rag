"""Turn one filing PDF into clean page text plus tables, in one fixed JSON shape.

For every page:
  - running headers, footers and page numbers are removed
  - words hyphenated across a line break are joined back together
  - tables are pulled out as rows (lists of cells) and as markdown, and their
    text is removed from the body so it is not stored twice
  - a page with no text layer is read with OCR (tesseract), if installed
  - digits are counted before and after cleanup; if any were lost or doubled,
    the page gets a "digit_mismatch" flag

There are no timestamps and no model calls, so the same PDF always gives the
same output.

Usage: python -m src.ingest.run   (see run.py)
"""

import hashlib
import re
from collections import Counter
from pathlib import Path

import pdfplumber

# A cell value in a financial table: 1,234  (1,234)  $1,234  12.5%  -0.3  or a dash for "none".
NUM_TOKEN = re.compile(r"^\(?-?\$?\d[\d,]*(\.\d+)?\)?%?$|^[—–-]$")
# Bits that SEC tables put in their own cell and that belong to a number.
STRAY_PREFIX = {"$", "(", "($"}
STRAY_SUFFIX = {")", "%", ")%", "%)"}

PAGE_NUMBER = re.compile(r"^(page\s+)?\d{1,3}(\s+of\s+\d{1,3})?$|^[-–]\s*\d{1,3}\s*[-–]$", re.I)
DIGITS = re.compile(r"\d")

MIN_TABLE_ROWS = 3        # fewer numeric lines than this is just a sentence with numbers
MIN_NUMBERS_PER_ROW = 2   # a table row has at least two numeric cells
MIN_TEXT_CHARS = 20       # below this a page is treated as having no text layer
MIN_NUMERIC_SHARE = 0.4   # share of filled cells in a ruled table that must hold a number
MAX_CELL_CHARS = 120      # a longer cell is a paragraph, so the box is not a table
MAX_LABEL_CHARS = 160     # a label-only row inside a table, like "Adjustments to reconcile ..."


# ---------------------------------------------------------------- metadata

def parse_doc_name(doc_name):
    """Best guess at company, period and type from a FinanceBench file name.

    "3M_2018_10K" -> 3M, 2018, 10k.  "BESTBUY_2024Q2_10Q" -> BESTBUY, 2024, 10q.
    "PEPSICO_2023_8K_dated-2023-05-30" -> PEPSICO, 2023, 8k.
    Used only when the dataset has no row for the filing.
    """
    parts = doc_name.split("_")
    company, period, doc_type = doc_name, None, ""
    for i, part in enumerate(parts):
        m = re.match(r"^(\d{4})(Q\d)?$", part)
        if m and i > 0:
            company = "_".join(parts[:i])
            period = int(m.group(1))
            rest = parts[i + 1] if i + 1 < len(parts) else ""
            doc_type = "Earnings" if rest.upper() == "EARNINGS" else rest.lower()
            break
    return {"company": company, "doc_type": doc_type, "doc_period": period, "doc_link": ""}


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------- tables

def clean_cell(cell):
    return re.sub(r"\s+", " ", cell or "").strip()


def merge_stray_cells(cells):
    """Glue "$", "(" onto the next cell and ")", "%" onto the previous one."""
    out = []
    carry = ""
    for c in cells:
        if c in STRAY_PREFIX:
            carry += c
            continue
        if c in STRAY_SUFFIX and out:
            out[-1] += c
            continue
        out.append(carry + c if carry else c)
        carry = ""
    if carry:
        out.append(carry)
    return out


def tidy_rows(rows):
    """Clean every cell, merge stray symbols and drop columns that are always empty."""
    rows = [merge_stray_cells([clean_cell(c) for c in row]) for row in rows]
    rows = [r for r in rows if any(r)]
    if not rows:
        return []
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    keep = [j for j in range(width) if any(r[j] for r in rows)]
    return [[r[j] for j in keep] for r in rows]


def to_markdown(rows):
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    lines = []
    for i, r in enumerate(rows):
        r = r + [""] * (width - len(r))
        lines.append("| " + " | ".join(c.replace("|", "/") for c in r) + " |")
        if i == 0:
            lines.append("|" + "---|" * width)
    return "\n".join(lines)


def split_numeric_line(line):
    """Split "Net sales $ 5,363 $ 4,869" into ["Net sales", "$5,363", "$4,869"].

    Returns None when the line does not end in at least two numeric cells.
    """
    tokens = line.split()
    tail = []
    while tokens and (NUM_TOKEN.match(tokens[-1]) or tokens[-1] in STRAY_PREFIX | STRAY_SUFFIX):
        tail.insert(0, tokens.pop())
    numbers = merge_stray_cells(tail)
    numbers = [n for n in numbers if n not in STRAY_PREFIX]
    if sum(1 for n in numbers if DIGITS.search(n)) < MIN_NUMBERS_PER_ROW:
        return None
    return [" ".join(tokens)] + numbers


def find_text_tables(lines):
    """Find tables without ruling lines: runs of lines that end in numbers.

    A label-only line (like "Operating activities") inside a run is kept as a
    row with empty number cells. Returns (tables, set of line indexes used).
    """
    tables, used = [], set()
    i = 0
    while i < len(lines):
        if split_numeric_line(lines[i]) is None:
            i += 1
            continue
        start, rows, j = i, [], i
        while j < len(lines):
            row = split_numeric_line(lines[j])
            if row is not None:
                rows.append(row)
                j += 1
                continue
            # Up to two label lines (a wrapped row label) may sit between numeric rows.
            gap = lines[j:j + 2]
            ahead = [split_numeric_line(l) for l in lines[j + 1:j + 3]]
            is_label = len(lines[j]) <= MAX_LABEL_CHARS and not lines[j].endswith(".")
            if is_label and ahead and ahead[0] is not None:
                rows.append([lines[j]])
                j += 1
                continue
            if (is_label and len(gap) == 2 and len(ahead) == 2 and ahead[0] is None
                    and ahead[1] is not None and len(gap[1]) <= MAX_LABEL_CHARS
                    and not gap[1].endswith(".")):
                rows.append([gap[0] + " " + gap[1]])
                j += 2
                continue
            break
        numeric_rows = sum(1 for r in rows if len(r) > 1)
        if numeric_rows >= MIN_TABLE_ROWS:
            above = [l for l in lines[max(0, start - 2):start] if len(l) <= 120 and not l.endswith(".")]
            caption = " / ".join(above)
            tables.append({"rows": tidy_rows(rows), "caption": caption, "line": start})
            used.update(range(start, j))
            i = j
        else:
            i = start + 1
    return tables, used


# ---------------------------------------------------------------- page text

def furniture_lines(pages_lines, edge=2):
    """Lines that repeat at the top or bottom of at least half the pages.

    Digits are masked first, so "Page 3" and "Page 4" count as the same line.
    """
    if len(pages_lines) < 3:
        return set()
    counts = Counter()
    for lines in pages_lines:
        edges = {DIGITS.sub("#", l) for l in lines[:edge] + lines[-edge:]}
        counts.update(edges)
    limit = len(pages_lines) / 2
    return {l for l, n in counts.items() if n >= limit}


def clean_lines(lines, furniture):
    kept = []
    for l in lines:
        l = l.strip()
        if not l or PAGE_NUMBER.match(l) or DIGITS.sub("#", l) in furniture:
            continue
        kept.append(l)
    return kept


def join_lines(lines):
    """Rejoin hyphenated words and wrap broken lines back into paragraphs."""
    out = []
    for l in lines:
        if out and re.search(r"[A-Za-z]-$", out[-1]) and l[:1].islower():
            out[-1] = out[-1][:-1] + l
        elif out and out[-1] and out[-1][-1] not in ".:;?!" and l[:1].islower():
            out[-1] += " " + l
        else:
            out.append(l)
    return "\n".join(out)


def ocr_page(page):
    """Read a scanned page with tesseract. Returns "" if OCR is not available."""
    try:
        import pytesseract
        image = page.to_image(resolution=300).original
        return pytesseract.image_to_string(image)
    except Exception:
        return ""


def ruled_tables(page):
    """Tables drawn with lines, found by pdfplumber. Returns (tables, bounding boxes)."""
    tables, boxes = [], []
    for t in page.find_tables():
        rows = tidy_rows(t.extract())
        # Boxes around a single heading or a two-line note are not tables.
        if len(rows) < 2 or max(len(r) for r in rows) < 2:
            continue
        # A box of footnote prose is not a table: most filled cells should hold a number.
        filled = [c for r in rows for c in r if c]
        if sum(1 for c in filled if DIGITS.search(c)) < MIN_NUMERIC_SHARE * len(filled):
            continue
        if any(len(c) > MAX_CELL_CHARS for c in filled):
            continue
        x0, top, x1, bottom = t.bbox
        above = page.crop((0, max(0, top - 40), page.width, top)).extract_text() or ""
        caption = above.strip().splitlines()[-1] if above.strip() else ""
        tables.append({"rows": rows, "caption": caption})
        boxes.append(t.bbox)
    return tables, boxes


def outside(boxes):
    def keep(obj):
        if obj.get("object_type") != "char":
            return True
        cx = (obj["x0"] + obj["x1"]) / 2
        cy = (obj["top"] + obj["bottom"]) / 2
        return not any(x0 <= cx <= x1 and t <= cy <= b for x0, t, x1, b in boxes)
    return keep


# ---------------------------------------------------------------- whole PDF

def extract_pdf(path, meta=None, use_ocr=True):
    """Extract one PDF. ``meta`` is the dataset row info (company, doc_type, ...)."""
    path = Path(path)
    doc_name = path.stem
    meta = meta or parse_doc_name(doc_name)

    raw = []  # per page: (body lines, ruled tables, ocr used, all lines incl. table text)
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            tables, boxes = ruled_tables(page)
            body_page = page.filter(outside(boxes)) if boxes else page
            text = body_page.extract_text() or ""
            ocr_used = False
            if len(text.strip()) < MIN_TEXT_CHARS and not tables and use_ocr and page.images:
                text = ocr_page(page)
                ocr_used = bool(text.strip())
            full = text if not boxes or ocr_used else (page.extract_text() or "")
            raw.append((text.splitlines(), tables, ocr_used, full.splitlines()))

    furniture = furniture_lines([[l.strip() for l in lines if l.strip()] for lines, _, _, _ in raw])

    pages = []
    for page_num, (lines, tables, ocr_used, full_lines) in enumerate(raw):
        lines = clean_lines(lines, furniture)
        # Digits on the page as pdfplumber reads it, before tables are cut out.
        expected_digits = sum(len(DIGITS.findall(l)) for l in clean_lines(full_lines, furniture))

        text_tables, used = find_text_tables(lines)
        body_lines = [l for i, l in enumerate(lines) if i not in used]
        all_tables = tables + [{"rows": t["rows"], "caption": t["caption"]} for t in text_tables]

        body = join_lines(body_lines)
        found_digits = len(DIGITS.findall(body))
        found_digits += sum(len(DIGITS.findall(c)) for t in all_tables for r in t["rows"] for c in r)

        flags = []
        if not body.strip() and not all_tables:
            flags.append("empty_page")
        if ocr_used:
            flags.append("ocr_used")
        if found_digits != expected_digits:
            flags.append("digit_mismatch")

        pages.append({
            "page_num": page_num,
            "text": body,
            "tables": [
                {"caption": t["caption"], "rows": t["rows"], "markdown": to_markdown(t["rows"])}
                for t in all_tables
            ],
            "flags": flags,
        })

    return {
        "doc_name": doc_name,
        "company": meta.get("company"),
        "doc_type": meta.get("doc_type"),
        "doc_period": meta.get("doc_period"),
        "doc_link": meta.get("doc_link", ""),
        "source_sha256": file_sha256(path),
        "n_pages": len(pages),
        "pages": pages,
    }
