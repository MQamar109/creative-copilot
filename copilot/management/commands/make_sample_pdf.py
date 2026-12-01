"""Render samples/brand-guide.md into samples/brand-guide.pdf.

    python manage.py make_sample_pdf

The brand guide is written and kept as Markdown, because that is what is
reviewable in a diff. The PDF is generated from it so the two can never
disagree, and so the demo has a real multi-page PDF to upload -- which is
what exercises page-numbered citations. Plain text has no pages to cite.
"""

from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


def build_styles():
    base = getSampleStyleSheet()
    return {
        "h1": ParagraphStyle("h1", parent=base["Heading1"], fontSize=20,
                             spaceAfter=14, leading=24),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontSize=14,
                             spaceBefore=16, spaceAfter=8, leading=18),
        "h3": ParagraphStyle("h3", parent=base["Heading3"], fontSize=11.5,
                             spaceBefore=12, spaceAfter=6, leading=15),
        "body": ParagraphStyle("body", parent=base["BodyText"], fontSize=10,
                               leading=15, spaceAfter=8, alignment=TA_LEFT),
    }


# reportlab's built-in Helvetica is a Latin-1 font: it cannot represent an
# em-dash or a curly quote, and they come back out of the PDF as U+FFFD.
# Those characters would then sit inside the text a citation quotes, which
# looks like a bug in our extraction rather than in a font from 1982.
# Shipping a Unicode TTF would fix it properly; folding to ASCII costs one
# dict and is invisible in the rendered page.
ASCII_FOLD = {
    "—": "--", "–": "-", "‘": "'", "’": "'",
    "“": '"', "”": '"', "·": "-", "…": "...",
    " ": " ",
}


def escape(text: str) -> str:
    """Fold to Latin-1-safe characters, then escape reportlab's HTML subset."""
    for bad, good in ASCII_FOLD.items():
        text = text.replace(bad, good)
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def inline(text: str) -> str:
    """Turn **bold** into reportlab's <b> tag. Nothing else is needed."""
    out, parts = "", escape(text).split("**")
    for i, part in enumerate(parts):
        out += f"<b>{part}</b>" if i % 2 else part
    return out


class Command(BaseCommand):
    help = "Render the sample brand guide from Markdown into a PDF."

    def handle(self, *args, **options) -> None:
        samples = Path(settings.BASE_DIR) / "samples"
        source = samples / "brand-guide.md"
        target = samples / "brand-guide.pdf"

        if not source.exists():
            self.stderr.write(f"{source} not found")
            return

        styles = build_styles()
        flow = []
        for line in source.read_text(encoding="utf-8").splitlines():
            line = line.rstrip()
            if not line or line == "---":
                flow.append(Spacer(1, 4))
            elif line.startswith("### "):
                flow.append(Paragraph(inline(line[4:]), styles["h3"]))
            elif line.startswith("## "):
                flow.append(Paragraph(inline(line[3:]), styles["h2"]))
            elif line.startswith("# "):
                flow.append(Paragraph(inline(line[2:]), styles["h1"]))
            else:
                flow.append(Paragraph(inline(line), styles["body"]))

        SimpleDocTemplate(
            str(target), pagesize=A4,
            leftMargin=22 * mm, rightMargin=22 * mm,
            topMargin=20 * mm, bottomMargin=20 * mm,
            title="Noor & Co - Brand and Creative Guide",
        ).build(flow)

        self.stdout.write(self.style.SUCCESS(f"wrote {target}"))
