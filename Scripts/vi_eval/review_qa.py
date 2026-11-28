"""Review QA drafts in a spreadsheet (Google Sheets/Excel) instead of editing JSON by hand.

  # 1) drafts -> CSV (open it in Google Sheets; reviewers fill the `keep` column and may edit question/answer)
  python -m Scripts.vi_eval.review_qa export --drafts outputs/vi_qa/drafts --out outputs/vi_qa/review.csv

  # 2) reviewed CSV -> drafts with `verified` set (then run finalize_qa on --out-dir)
  python -m Scripts.vi_eval.review_qa apply --csv review.csv --drafts outputs/vi_qa/drafts --out-dir outputs/vi_qa/reviewed

`keep` counts as yes for: x, 1, y, yes, true, ok, co, có (case-insensitive). Anything else (or empty) is rejected.
Answers of List questions may be written as ["a", "b"] or ['a', 'b']; they are stored as a Python-literal string
like the rest of the dataset ("['a', 'b']").
"""
import argparse
import ast
import csv
import json
import re
from pathlib import Path
from typing import Dict, List

COLUMNS = ["id", "doc_uuid", "question_type", "answer_format", "question", "answer",
           "evidence_pages", "keep", "reviewer_note"]
YES = {"x", "1", "y", "yes", "true", "ok", "co", "có"}


def _answer_cell(rec: dict) -> str:
    ans = rec.get("answer")
    return json.dumps(ans, ensure_ascii=False) if isinstance(ans, list) else str(ans)


def _parse_list(cell: str):
    for loader in (json.loads, ast.literal_eval):
        try:
            value = loader(cell)
        except (ValueError, SyntaxError):
            continue
        if isinstance(value, list):
            return [str(v) for v in value]
    return None


def export_rows(drafts_dir: Path) -> List[dict]:
    rows = []
    for path in sorted(Path(drafts_dir).glob("*.json")):
        for i, rec in enumerate(json.loads(path.read_text(encoding="utf-8"))):
            rows.append({
                "id": f"{path.stem}#{i}", "doc_uuid": rec.get("doc_uuid", path.stem),
                "question_type": rec.get("question_type", ""), "answer_format": rec.get("answer_format", ""),
                "question": rec.get("question", ""), "answer": _answer_cell(rec),
                "evidence_pages": rec.get("evidence_pages", ""),
                "keep": "x" if rec.get("verified") is True else "",
                "reviewer_note": rec.get("reviewer_note", ""),
            })
    return rows


FORMATS = {"Str", "Int", "Float", "List", "None"}


def _check_answer(fmt: str, answer: str):
    """Return an error message when `answer` does not fit `fmt`, else None."""
    if fmt == "List" and _parse_list(answer) is None:
        return f"List answer must be a JSON array like [\"a\", \"b\"], got {answer!r}"
    if fmt == "Int" and not re.fullmatch(r"-?\d+", answer.strip()):
        return f"Int answer must be an integer, got {answer!r}"
    if fmt == "Float":
        try:
            float(answer.replace(",", "."))
        except ValueError:
            return f"Float answer must be a number, got {answer!r}"
    return None


def apply_rows(rows: List[dict], drafts_dir: Path, out_dir: Path) -> Dict[str, int]:
    """Apply sheet rows to the drafts. Only rows marked `keep` are edited; all errors are reported together."""
    drafts = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in Path(drafts_dir).glob("*.json")}
    kept = changed = 0
    errors: List[str] = []
    for row in rows:
        stem, _, idx = row["id"].rpartition("#")
        if stem not in drafts or not idx.isdigit() or int(idx) >= len(drafts[stem]):
            errors.append(f"row id {row['id']!r} does not match any draft")
            continue
        rec = drafts[stem][int(idx)]
        keep = (row.get("keep") or "").strip().lower() in YES
        rec["verified"] = keep
        note = (row.get("reviewer_note") or "").strip()
        if note:
            rec["reviewer_note"] = note
        if not keep:
            continue
        kept += 1

        question = (row.get("question") or "").strip()
        if question and question != rec.get("question"):
            rec["question"] = question
            changed += 1
        fmt = (row.get("answer_format") or "").strip()
        if fmt and fmt != rec.get("answer_format"):
            if fmt not in FORMATS:
                errors.append(f"{row['id']}: unknown answer_format {fmt!r}")
                continue
            rec["answer_format"] = fmt
            changed += 1
        pages = (row.get("evidence_pages") or "").strip()
        if pages and pages != str(rec.get("evidence_pages")):
            rec["evidence_pages"] = pages
            changed += 1
        cell = (row.get("answer") or "").strip()
        if cell and cell != _answer_cell(rec):
            changed += 1
            rec["answer"] = cell
        # normalise List answers to the dataset convention (Python-literal string) and validate every kept row
        answer = str(rec.get("answer", ""))
        if rec["question_type"] != "unanswerable":
            problem = _check_answer(rec["answer_format"], answer)
            if problem:
                errors.append(f"{row['id']}: {problem}")
            elif rec["answer_format"] == "List":
                rec["answer"] = str(_parse_list(answer))
    if errors:
        raise ValueError(f"{len(errors)} problem(s) in the sheet:\n" + "\n".join(errors))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for stem, recs in drafts.items():
        (out_dir / f"{stem}.json").write_text(json.dumps(recs, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"rows": len(rows), "kept": kept, "edited_fields": changed}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export")
    ex.add_argument("--drafts", default="outputs/vi_qa/drafts")
    ex.add_argument("--out", default="outputs/vi_qa/review.csv")
    ap = sub.add_parser("apply")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--drafts", default="outputs/vi_qa/drafts")
    ap.add_argument("--out-dir", default="outputs/vi_qa/reviewed")
    args = parser.parse_args(argv)

    if args.cmd == "export":
        rows = export_rows(Path(args.drafts))
        with open(args.out, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"{len(rows)} drafts -> {args.out}")
    else:
        with open(args.csv, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        stats = apply_rows(rows, Path(args.drafts), Path(args.out_dir))
        print(f"{stats['rows']} rows, {stats['kept']} kept, {stats['edited_fields']} fields edited -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
