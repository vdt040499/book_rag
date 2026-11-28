import csv
import json

import pytest

from Scripts.vi_eval.review_qa import apply_rows, export_rows, main

DRAFTS = [
    {"question": "Ai quyết định?", "answer": "Thủ tướng", "answer_format": "Str", "question_type": "single",
     "evidence_pages": "[3]", "doc_uuid": "d", "verified": False, "reviewer_note": ""},
    {"question": "Các nền tảng nào?", "answer": "['a', 'b']", "answer_format": "List", "question_type": "multi",
     "evidence_pages": "[4, 9]", "doc_uuid": "d", "verified": False, "reviewer_note": ""},
    {"question": "Bao nhiêu?", "answer": "8", "answer_format": "Int", "question_type": "single",
     "evidence_pages": "[10]", "doc_uuid": "d", "verified": False, "reviewer_note": ""},
]


@pytest.fixture
def drafts(tmp_path):
    d = tmp_path / "drafts"
    d.mkdir()
    (d / "d.json").write_text(json.dumps(DRAFTS, ensure_ascii=False), encoding="utf-8")
    return d


def test_export_rows_serializes_list_answers_and_ids(drafts):
    rows = export_rows(drafts)
    assert [r["id"] for r in rows] == ["d#0", "d#1", "d#2"]
    assert rows[1]["answer"] == "['a', 'b']"
    assert rows[2]["answer"] == "8"
    assert all(r["keep"] == "" for r in rows)


def test_apply_marks_verified_and_keeps_unchanged_answer_types(drafts, tmp_path):
    rows = export_rows(drafts)
    rows[0]["keep"] = "x"
    rows[2]["keep"] = "Có"
    stats = apply_rows(rows, drafts, tmp_path / "out")
    out = json.loads((tmp_path / "out" / "d.json").read_text(encoding="utf-8"))
    assert [r["verified"] for r in out] == [True, False, True]
    assert out[1]["answer"] == "['a', 'b']"  # untouched list answer keeps its string form
    assert stats == {"rows": 3, "kept": 2, "edited_fields": 0}


def test_apply_applies_edits_and_parses_list(drafts, tmp_path):
    rows = export_rows(drafts)
    rows[0]["question"] = "Ai là người quyết định lộ trình?"
    rows[1]["answer"] = '["a", "b", "c"]'
    rows[1]["keep"] = "yes"
    rows[1]["reviewer_note"] = "thêm c"
    apply_rows(rows, drafts, tmp_path / "out")
    out = json.loads((tmp_path / "out" / "d.json").read_text(encoding="utf-8"))
    assert out[0]["question"] == "Ai là người quyết định lộ trình?"
    assert out[1]["answer"] == "['a', 'b', 'c']" and out[1]["reviewer_note"] == "thêm c"
    rows[1]["answer"] = "['x', 'y']"  # Python-literal form is accepted too
    apply_rows(rows, drafts, tmp_path / "out2")
    assert json.loads((tmp_path / "out2" / "d.json").read_text(encoding="utf-8"))[1]["answer"] == "['x', 'y']"


def test_apply_rejects_bad_list_and_unknown_ids(drafts, tmp_path):
    rows = export_rows(drafts)
    rows[1]["answer"] = "a, b"
    with pytest.raises(ValueError, match="JSON array"):
        apply_rows(rows, drafts, tmp_path / "out")
    with pytest.raises(ValueError, match="does not match"):
        apply_rows([{"id": "zzz#0"}], drafts, tmp_path / "out")


def test_cli_roundtrip_through_csv(drafts, tmp_path):
    out_csv = tmp_path / "r.csv"
    assert main(["export", "--drafts", str(drafts), "--out", str(out_csv)]) == 0
    with open(out_csv, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    rows[0]["keep"] = "1"
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    assert main(["apply", "--csv", str(out_csv), "--drafts", str(drafts), "--out-dir", str(tmp_path / "o")]) == 0
    out = json.loads((tmp_path / "o" / "d.json").read_text(encoding="utf-8"))
    assert out[0]["verified"] is True and out[1]["verified"] is False
