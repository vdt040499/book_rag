import json

import pytest

from Scripts.vi_eval.prepare_books import (
    build_dataset, check_pdf, main, slugify, unique_ids, vietnamese_ratio,
)

pymupdf = pytest.importorskip("pymupdf")

VI_PARAGRAPH = (
    "Luật này quy định về dữ liệu số, hoạt động xử lý dữ liệu và quyền, nghĩa vụ của "
    "cơ quan, tổ chức, cá nhân có liên quan đến dữ liệu. Chương này được áp dụng đối với "
    "mọi trường hợp được nêu trong văn bản hiện hành của nước Việt Nam. " * 4
)


FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "C:/Windows/Fonts/arial.ttf",
]


def _vi_font():
    import os

    for path in FONT_CANDIDATES:
        if os.path.exists(path) and pymupdf.Font(fontfile=path).has_glyph(ord("ữ")):
            return path
    return None


needs_vi_font = pytest.mark.skipif(_vi_font() is None, reason="no system font with Vietnamese glyphs")


def make_pdf(path, pages, text):
    doc = pymupdf.open()
    font = _vi_font()
    for _ in range(pages):
        page = doc.new_page()
        kwargs = {"fontfile": font, "fontname": "vi"} if font else {"fontname": "helv"}
        page.insert_textbox(pymupdf.Rect(40, 40, 555, 800), text, fontsize=9, **kwargs)
    doc.save(str(path))


def test_slugify_removes_diacritics_and_spaces():
    assert slugify("Luật Dữ liệu 2024") == "luat-du-lieu-2024"
    assert slugify("Đắm mình_vào  Học Sâu") == "dam-minh-vao-hoc-sau"


def test_vietnamese_ratio_distinguishes_languages():
    assert vietnamese_ratio("Luật này quy định về dữ liệu và quyền của cá nhân") > 0.15
    assert vietnamese_ratio("This law regulates data processing and rights") < 0.05
    assert vietnamese_ratio("") == 0.0


def test_unique_ids_disambiguates_collisions():
    from pathlib import Path
    from Scripts.vi_eval.prepare_books import BookCheck

    checks = [BookCheck(Path("a.pdf"), "x"), BookCheck(Path("b.pdf"), "x")]
    unique_ids(checks)
    assert [c.doc_uuid for c in checks] == ["x", "x-2"]


def test_check_rejects_short_and_empty_pdfs(tmp_path):
    short = tmp_path / "short.pdf"
    make_pdf(short, 3, VI_PARAGRAPH)
    scanned = tmp_path / "scan.pdf"
    make_pdf(scanned, 20, "")
    assert any("pages" in e for e in check_pdf(short).errors)
    assert any("scanned" in e for e in check_pdf(scanned).errors)


def test_check_rejects_non_vietnamese(tmp_path):
    english = tmp_path / "en.pdf"
    make_pdf(english, 20, "This is an English paragraph about machine learning methods and data. " * 12)
    assert any("Vietnamese" in e for e in check_pdf(english).errors)


@needs_vi_font
def test_good_pdf_passes_and_main_writes_relative_dataset(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "sach").mkdir(parents=True)
    make_pdf(tmp_path / "data" / "sach" / "Luật Dữ liệu.pdf", 20, VI_PARAGRAPH)
    make_pdf(tmp_path / "data" / "sach" / "bad.pdf", 2, VI_PARAGRAPH)
    out = tmp_path / "ds.json"
    assert main(["--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data == [{"doc_uuid": "luat-du-lieu", "doc_path": "data/sach/Luật Dữ liệu.pdf"}]


def test_check_only_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "sach").mkdir(parents=True)
    make_pdf(tmp_path / "data" / "sach" / "a.pdf", 20, VI_PARAGRAPH)
    out = tmp_path / "ds.json"
    main(["--out", str(out), "--check-only"])
    assert not out.exists()


def test_main_without_pdfs_fails(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "sach").mkdir(parents=True)
    assert main(["--out", str(tmp_path / "ds.json")]) == 1
