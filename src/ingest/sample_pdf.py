"""Build a small fake 10-K PDF for tests: running header and footer, page
numbers, SEC headings, a word hyphenated across lines, a table without ruling
lines and a table drawn with lines.

    python -m src.ingest.sample_pdf data/pdfs/SAMPLECO_2023_10K.pdf
"""

import sys
from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

HEADER = "SampleCo Inc. Annual Report 2023"
FOOTER = "See accompanying notes."

CASH_FLOW = [
    ("Years ended December 31", "", "", ""),
    ("(In millions)", "2023", "2022", "2021"),
    ("Net income", "$ 1,250", "$ 1,100", "$ 980"),
    ("Depreciation and amortization", "310", "295", "280"),
    ("Purchases of property, plant and equipment", "(415)", "(390)", "(372)"),
    ("Net cash provided by operating activities", "$ 1,145", "$ 1,005", "$ 888"),
]

SEGMENTS = [
    ["Segment", "2023", "2022"],
    ["Industrial", "4,210", "3,980"],
    ["Consumer", "2,775", "2,640"],
    ["Total", "6,985", "6,620"],
]


def _frame(c, page_no):
    c.setFont("Helvetica", 8)
    c.drawString(72, 760, HEADER)
    c.drawString(72, 40, FOOTER)
    c.drawCentredString(306, 25, str(page_no))
    c.setFont("Helvetica", 10)


def build(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(path), pagesize=letter, invariant=1)

    # Page 0: business section with a hyphenated word.
    _frame(c, 1)
    y = 720
    for line in [
        "Item 1. Business",
        "SampleCo makes industrial adhesives and consumer cleaning products. The com-",
        "pany sells through distributors in North America and Europe.",
        "Item 1A. Risk Factors",
        "Raw material prices may rise and reduce margins.",
    ]:
        c.drawString(72, y, line)
        y -= 16
    c.showPage()

    # Page 1: cash flow table with no ruling lines.
    _frame(c, 2)
    c.drawString(72, 720, "Item 8. Financial Statements")
    c.drawString(72, 700, "Consolidated Statements of Cash Flows")
    y = 676
    for label, *vals in CASH_FLOW:
        c.drawString(72, y, label)
        for x, v in zip((360, 430, 500), vals):
            c.drawRightString(x + 40, y, v)
        y -= 16
    c.showPage()

    # Page 2: segment table drawn with lines.
    _frame(c, 3)
    c.drawString(72, 720, "Note 5. Segment Information")
    c.drawString(72, 700, "Net sales by segment (in millions)")
    top, row_h, xs = 680, 18, [72, 252, 352, 452]
    for i, row in enumerate(SEGMENTS):
        y = top - i * row_h
        for j, cell in enumerate(row):
            c.drawString(xs[j] + 4, y - 13, cell)
    for i in range(len(SEGMENTS) + 1):
        c.line(xs[0], top - i * row_h, xs[-1], top - i * row_h)
    for x in xs:
        c.line(x, top, x, top - len(SEGMENTS) * row_h)
    c.showPage()

    c.save()
    return path


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "data/pdfs/SAMPLECO_2023_10K.pdf")
