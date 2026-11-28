"""Scan a folder of PDFs, sanity-check each one and write the book list dataset.

Usage (from repo root):
  python -m Scripts.vi_eval.prepare_books                       # data/sach -> cfg/sach_dataset.json
  python -m Scripts.vi_eval.prepare_books --check-only          # report only, write nothing

Checks per PDF: page count, extractable text (not a scan), Vietnamese diacritic ratio,
outline/heading presence. Files failing a hard check are excluded from the dataset.
Requires PyMuPDF (`pip install pymupdf`).
"""
import argparse
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

MIN_PAGES = 15
MIN_CHARS_PER_PAGE = 300       # below this the PDF is most likely scanned images
MIN_VI_RATIO = 0.15            # share of letters carrying a Vietnamese diacritic
SAMPLE_PAGES = 12
HEADING_RE = re.compile(r"^\s*(Chương|Phần|Mục|Điều|Chapter|\d+(\.\d+)*[.)]?)\s+\S", re.M)


@dataclass
class BookCheck:
    path: Path
    doc_uuid: str
    pages: int = 0
    chars_per_page: float = 0.0
    vi_ratio: float = 0.0
    has_structure: bool = False
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def slugify(stem: str) -> str:
    """'Luật Dữ liệu 2024' -> 'luat-du-lieu-2024' (ASCII, lowercase, dash separated)."""
    text = stem.replace("đ", "d").replace("Đ", "D")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def vietnamese_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    # NFD splits every toned/marked vowel (ă â ê ô ơ ư + tones) into base + combining mark; đ is special-cased.
    marked = sum(1 for c in letters if c.lower() == "đ" or unicodedata.normalize("NFD", c) != c)
    return marked / len(letters)


def check_pdf(path: Path) -> BookCheck:
    import pymupdf  # imported lazily so the module imports without it

    check = BookCheck(path=path, doc_uuid=slugify(path.stem))
    try:
        doc = pymupdf.open(str(path))
    except Exception as exc:  # corrupt or encrypted file
        check.errors.append(f"cannot open: {exc}")
        return check

    check.pages = len(doc)
    step = max(1, check.pages // SAMPLE_PAGES)
    sampled = [doc[i].get_text() for i in range(0, check.pages, step)][:SAMPLE_PAGES]
    text = "".join(sampled)
    check.chars_per_page = len(text) / max(1, len(sampled))
    check.vi_ratio = vietnamese_ratio(text)
    check.has_structure = bool(doc.get_toc()) or len(HEADING_RE.findall(text)) >= 3

    if check.pages < MIN_PAGES:
        check.errors.append(f"only {check.pages} pages (< {MIN_PAGES})")
    if check.chars_per_page < MIN_CHARS_PER_PAGE:
        check.errors.append(f"little extractable text ({check.chars_per_page:.0f} chars/page): scanned PDF?")
    elif check.vi_ratio < MIN_VI_RATIO:
        check.errors.append(f"not Vietnamese enough (diacritic ratio {check.vi_ratio:.2f} < {MIN_VI_RATIO})")
    if not check.has_structure:
        check.warnings.append("no outline/headings detected: C1 breadcrumbs will have little to work with")
    return check


def unique_ids(checks: List[BookCheck]) -> None:
    seen = {}
    for c in checks:
        base = c.doc_uuid or "book"
        n = seen.get(base, 0)
        seen[base] = n + 1
        c.doc_uuid = base if n == 0 else f"{base}-{n + 1}"


def build_dataset(checks: List[BookCheck], repo_root: Path) -> List[dict]:
    out = []
    for c in checks:
        if not c.ok:
            continue
        try:
            rel = c.path.resolve().relative_to(repo_root.resolve())
        except ValueError:
            rel = c.path.resolve()
        out.append({"doc_uuid": c.doc_uuid, "doc_path": str(rel)})
    return out


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdf-dir", default="data/sach")
    parser.add_argument("--out", default="cfg/sach_dataset.json")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)

    pdfs = sorted(Path(args.pdf_dir).glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found in {args.pdf_dir}")
        return 1
    checks = [check_pdf(p) for p in pdfs]
    unique_ids(checks)

    print("| doc_uuid | pages | chars/page | vi_ratio | structure | status |")
    print("|---|---|---|---|---|---|")
    for c in checks:
        status = "OK" if c.ok else "REJECT: " + "; ".join(c.errors)
        if c.warnings:
            status += " (warn: " + "; ".join(c.warnings) + ")"
        print(f"| {c.doc_uuid} | {c.pages} | {c.chars_per_page:.0f} | {c.vi_ratio:.2f} | "
              f"{'yes' if c.has_structure else 'no'} | {status} |")

    dataset = build_dataset(checks, Path.cwd())
    print(f"\n{len(dataset)}/{len(checks)} PDFs accepted.")
    if len(dataset) < 5:
        print("WARNING: the design needs at least 5 books.")
    if not args.check_only:
        Path(args.out).write_text(json.dumps(dataset, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
