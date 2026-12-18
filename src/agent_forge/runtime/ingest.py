"""Turn source documents into a corpus the gates can check quotes against.

The claims gate compares quotes character for character with the corpus files, so how a PDF
becomes text decides what can be quoted. Doing that conversion by hand, differently each time,
makes the result depend on the operator. `ingest` does it one way:

- PDF (pypdf, or the `pdftotext` program if pypdf is missing), DOCX, HTML, Markdown and text;
- running headers, footers and page counters are removed (lines repeated across pages);
- wrapped lines are joined into paragraphs and words hyphenated across lines are rejoined, so
  sentences survive intact;
- pages with no text layer (scans, images) are reported, because text that was never extracted
  cannot be searched or quoted and nobody would otherwise know it is missing.
"""
from __future__ import annotations

import html
import json
import re
import shutil
import subprocess
import zipfile
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

SUPPORTED = (".pdf", ".docx", ".html", ".htm", ".md", ".txt")
THIN_PAGE_CHARS = 80  # a page with less text than this is reported as possibly scanned
REPORT_NAME = "_ingest.json"

_PAGE_COUNTER_RE = re.compile(r"^(?:page\s+)?\d{1,4}\s*(?:/|of)\s*\d{1,4}$", re.IGNORECASE)
_URL_LINE_RE = re.compile(r"^https?://\S+(?:\s+\d{1,4}\s*/\s*\d{1,4})?$")
_DATE_STAMP_RE = re.compile(r"^\d{1,2}/\d{1,2}/\d{2,4},?\s+\d{1,2}:\d{2}")
_BULLET_RE = re.compile(r"^(?:[-*+\u2022\u00b7]|\d{1,3}[.)])\s+")
_END_RE = re.compile(r"[.!?:;][\"')\]]?$")


class IngestError(RuntimeError):
    pass


def slugify(stem: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", stem).strip("_").lower()
    return slug[:80] or "document"


# --------------------------------------------------------------------------- #
# extraction: one list of page texts per document
# --------------------------------------------------------------------------- #


def _pdf_pages(path: Path) -> list[str]:
    try:
        import pypdf
    except ImportError:
        pypdf = None
    if pypdf is not None:
        try:
            import logging

            logging.getLogger("pypdf").setLevel(logging.ERROR)  # malformed-xref chatter is not the user's problem
            reader = pypdf.PdfReader(str(path))
            return [(page.extract_text() or "") for page in reader.pages]
        except Exception as exc:  # noqa: BLE001 - any parser failure falls back to pdftotext, then reports
            first_error: Exception | None = exc
    else:
        first_error = None
    exe = shutil.which("pdftotext")
    if exe:
        done = subprocess.run([exe, str(path), "-"], capture_output=True, text=True, timeout=300, check=False)
        if done.returncode == 0:
            pages = done.stdout.split("\f")
            return pages[:-1] if pages and not pages[-1].strip() else pages
    if first_error is not None:
        raise IngestError(f"{path.name}: could not read the PDF ({first_error})")
    raise IngestError(f'{path.name}: reading PDFs needs pypdf (pip install "agent-forge[ingest]") or the pdftotext program')


def _docx_pages(path: Path) -> list[str]:
    try:
        with zipfile.ZipFile(path) as z:
            xml = z.read("word/document.xml").decode("utf-8", errors="replace")
    except (KeyError, zipfile.BadZipFile, OSError) as exc:
        raise IngestError(f"{path.name}: not a readable .docx file ({exc})") from exc
    paras = []
    for para in re.findall(r"<w:p[ >].*?</w:p>", xml, flags=re.DOTALL):
        para = re.sub(r"<w:tab/>", "\t", para)
        para = re.sub(r"<w:br/>|<w:cr/>", "\n", para)
        text = html.unescape("".join(re.findall(r"<w:t(?: [^>]*)?>(.*?)</w:t>", para, flags=re.DOTALL)))
        style = re.search(r'<w:pStyle w:val="([^"]+)"', para)
        if text.strip():
            if style and style.group(1).lower().startswith("heading"):
                level = re.sub(r"\D", "", style.group(1)) or "2"
                text = "#" * min(max(int(level), 1), 6) + " " + text.strip()
            paras.append(text.strip())
    return ["\n\n".join(paras)]


class _HtmlText(HTMLParser):
    _SKIP = frozenset({"script", "style", "noscript", "svg", "head", "nav", "footer", "form", "button"})
    _BLOCK = frozenset({"p", "div", "br", "li", "tr", "section", "article", "blockquote", "pre", "ul", "ol", "table", "td", "th"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag in self._SKIP:
            self._skip += 1
        elif not self._skip and re.fullmatch(r"h[1-6]", tag):
            self.out.append("\n\n" + "#" * int(tag[1]) + " ")
        elif not self._skip and tag in self._BLOCK:
            self.out.append("\n\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP:
            self._skip = max(0, self._skip - 1)
        elif not self._skip and (tag in self._BLOCK or re.fullmatch(r"h[1-6]", tag)):
            self.out.append("\n\n")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.out.append(data)


def _html_pages(path: Path) -> list[str]:
    parser = _HtmlText()
    parser.feed(path.read_text(encoding="utf-8", errors="replace"))
    lines = [re.sub(r"[ \t\r\f\v]+", " ", ln).strip() for ln in "".join(parser.out).split("\n")]
    return ["\n".join(lines)]


# --------------------------------------------------------------------------- #
# cleaning
# --------------------------------------------------------------------------- #


EDGE_LINES = 3  # headers and footers live in the first and last few lines of a page


def _edge(lines: list[str]) -> list[tuple[int, str]]:
    """(index, line) of the non-empty lines at the top and bottom of a page."""
    filled = [(i, ln) for i, ln in enumerate(lines) if ln]
    return filled[:EDGE_LINES] + filled[-EDGE_LINES:] if len(filled) > 2 * EDGE_LINES else filled


def _furniture(pages: list[list[str]]) -> set[str]:
    """Lines repeated at the top or bottom of many pages (running titles, URLs, timestamps).

    Only page edges are considered: a sentence that happens to recur in the body is content.
    """
    if len(pages) < 3:
        return set()
    seen: Counter[str] = Counter()
    for lines in pages:
        for line in {re.sub(r"\d+", "#", ln) for _, ln in _edge(lines)}:
            seen[line] += 1
    need = max(3, round(len(pages) * 0.4))
    return {line for line, n in seen.items() if n >= need and len(line) < 200}


def _reflow(lines: list[str]) -> list[str]:
    """Join visually wrapped lines into paragraphs without ever merging two real paragraphs' sentences apart."""
    widths = sorted(len(ln) for ln in lines if ln)
    full = widths[int(len(widths) * 0.8)] if widths else 0  # roughly the width of a full line
    paras: list[str] = []
    cur = ""
    for line in lines:
        if not line:
            if cur:
                paras.append(cur)
                cur = ""
            continue
        heading = line.startswith("#")
        starts_block = heading or bool(_BULLET_RE.match(line))
        prev_done = bool(cur) and bool(_END_RE.search(cur)) and len(cur.rsplit("\n", 1)[-1]) < full * 0.75
        if cur and (starts_block or prev_done or cur.startswith("#")):
            paras.append(cur)
            cur = ""
        if cur.endswith("-") and len(cur) > 1 and cur[-2].isalpha() and line[:1].islower():
            cur = cur[:-1] + line  # a word hyphenated across lines
        else:
            cur = f"{cur} {line}" if cur else line
        cur = cur.replace("\n", " ")
    if cur:
        paras.append(cur)
    return [re.sub(r"\s+", " ", p).strip() for p in paras if p.strip()]


def clean_pages(pages: list[str], *, reflow: bool = True) -> tuple[str, dict[str, Any]]:
    split = [[re.sub(r"[ \t\u00a0]+", " ", ln).strip() for ln in page.replace("\r", "").split("\n")] for page in pages]
    furniture = _furniture(split)
    dropped = 0
    body: list[str] = []
    thin: list[int] = []
    for number, lines in enumerate(split, 1):
        kept = []
        edge = {i for i, _ in _edge(lines)}
        for i, ln in enumerate(lines):
            at_edge = i in edge
            if ln and ((at_edge and re.sub(r"\d+", "#", ln) in furniture) or _PAGE_COUNTER_RE.match(ln)
                       or _URL_LINE_RE.match(ln) or (at_edge and _DATE_STAMP_RE.match(ln))):
                dropped += 1
                continue
            kept.append(ln)
        if sum(len(ln) for ln in kept) < THIN_PAGE_CHARS:
            thin.append(number)
        body.extend(kept)
        # no forced paragraph break at a page boundary: sentences run across pages
    paras = _reflow(body) if reflow else [p.strip() for p in re.split(r"\n\s*\n", "\n".join(body)) if p.strip()]
    text = "\n\n".join(paras)
    return text, {"pages": len(pages), "thin_pages": thin, "furniture_lines_removed": dropped, "paragraphs": len(paras)}


def ingest_file(path: Path) -> tuple[str, dict[str, Any]]:
    """Return (markdown text, report) for one source document."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        text, report = clean_pages(_pdf_pages(path))
    elif suffix == ".docx":
        text, report = clean_pages(_docx_pages(path), reflow=False)
    elif suffix in (".html", ".htm"):
        text, report = clean_pages(_html_pages(path), reflow=False)
    elif suffix in (".md", ".txt"):
        raw = path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
        text, report = raw.strip(), {"pages": 1, "thin_pages": [], "furniture_lines_removed": 0,
                                    "paragraphs": len(re.split(r"\n\s*\n", raw.strip()))}
    else:
        raise IngestError(f"{path.name}: unsupported type '{suffix}' (supported: {', '.join(SUPPORTED)})")
    if not text.lstrip().startswith("#"):
        title = re.sub(r"[_\-]+", " ", path.stem).strip() or "Document"
        text = f"# {title}\n\n{text}"
    report.update(source=str(path), chars=len(text))
    warnings = []
    if report["thin_pages"]:
        if len(report["thin_pages"]) == report["pages"]:
            warnings.append("no page has a text layer: this looks like a scan; run OCR first, nothing here can be quoted")
        else:
            pages = ", ".join(map(str, report["thin_pages"][:20]))
            warnings.append(f"page(s) {pages} have little or no text (blank, image or scanned): their content is NOT in the corpus")
    if report["chars"] < 200:
        warnings.append("almost no text was extracted")
    report["warnings"] = warnings
    return text.rstrip() + "\n", report


def ingest(sources: list[Path], out_dir: Path, *, force: bool = False) -> list[dict[str, Any]]:
    """Convert files (and the supported files inside directories) into `out_dir` as .md documents."""
    files: list[Path] = []
    for src in sources:
        src = Path(src)
        if src.is_dir():
            files += sorted(p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED)
        elif src.is_file():
            files.append(src)
        else:
            raise IngestError(f"{src}: no such file or directory")
    if not files:
        raise IngestError("nothing to ingest: no supported files found (" + ", ".join(SUPPORTED) + ")")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reports: list[dict[str, Any]] = []
    taken: set[str] = set()
    for path in files:
        name = slugify(path.stem)
        while name in taken:
            name += "_2"
        taken.add(name)
        target = out_dir / f"{name}.md"
        if target.exists() and not force:
            raise IngestError(f"{target} already exists (use --force to overwrite)")
        text, report = ingest_file(path)
        target.write_text(text, encoding="utf-8")
        report["output"] = str(target)
        reports.append(report)
    (out_dir / REPORT_NAME).write_text(json.dumps({"documents": reports}, indent=2), encoding="utf-8")
    return reports
