"""Validate reviewed drafts and export the evaluation dataset.

Usage: python -m Scripts.vi_eval.finalize_qa --drafts outputs/vi_qa/drafts
"""
import argparse
import ast
import json
import os
from collections import Counter
from pathlib import Path
from typing import List, Tuple

import yaml

from Scripts.vi_eval.qa_common import TARGET

FORMATS = {"Str", "Int", "Float", "List", "None"}
SOURCES = {"Pure-text", "Table", "Figure", "Layout"}
REVIEW_FIELDS = ("verified", "reviewer_note")


def _validate(rec: dict) -> List[str]:
    errors = []
    for key in ("question", "answer", "doc_uuid", "doc_path"):
        if not str(rec.get(key, "")).strip():
            errors.append(f"missing {key}")
    if rec.get("answer_format") not in FORMATS:
        errors.append(f"bad answer_format {rec.get('answer_format')!r}")
    if rec.get("question_type") not in TARGET:
        errors.append(f"bad question_type {rec.get('question_type')!r}")
    is_na = rec.get("question_type") == "unanswerable"
    if is_na != (rec.get("answer") == "Not answerable" and rec.get("answer_format") == "None"):
        errors.append("unanswerable must have answer 'Not answerable' and format 'None'")
    try:
        pages = ast.literal_eval(rec.get("evidence_pages", ""))
        sources = ast.literal_eval(rec.get("evidence_sources", ""))
        if not isinstance(pages, list) or not all(isinstance(p, int) and p >= 1 for p in pages):
            errors.append("evidence_pages must be a list of 1-based ints")
        if not isinstance(sources, list) or not set(sources) <= SOURCES:
            errors.append("evidence_sources has unknown values")
        if not is_na and not pages:
            errors.append("answerable question needs evidence_pages")
    except (ValueError, SyntaxError):
        errors.append("evidence_pages/evidence_sources not parseable")
    return errors


def finalize(drafts: List[dict], repo_root: Path) -> Tuple[List[dict], List[str]]:
    records, problems = [], []
    for i, rec in enumerate(d for d in drafts if d.get("verified") is True):
        errors = _validate(rec)
        if errors:
            problems.append(f"#{i} [{rec.get('doc_uuid')}] {rec.get('question', '')[:60]!r}: {'; '.join(errors)}")
            continue
        clean = {k: v for k, v in rec.items() if k not in REVIEW_FIELDS}
        if os.path.isabs(clean["doc_path"]):
            clean["doc_path"] = os.path.relpath(clean["doc_path"], repo_root)
        records.append(clean)
    if problems:
        raise ValueError("Invalid verified records:\n" + "\n".join(problems))

    warnings = []
    counts = Counter((r["doc_uuid"], r["question_type"]) for r in records)
    for doc in sorted({r["doc_uuid"] for r in records}):
        for qtype, target in TARGET.items():
            got = counts.get((doc, qtype), 0)
            if abs(got - target) > 1:
                warnings.append(f"{doc}: {qtype} has {got}, target {target}")
    return records, warnings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--drafts", default="outputs/vi_qa/drafts")
    parser.add_argument("--out-json", default="cfg/sach_vi_qa_dataset.json")
    parser.add_argument("--out-yaml", default="cfg/sach_vi_qa.yaml")
    args = parser.parse_args()

    drafts = []
    for path in sorted(Path(args.drafts).glob("*.json")):
        drafts.extend(json.loads(path.read_text(encoding="utf-8")))
    records, warnings = finalize(drafts, repo_root=Path.cwd())
    for w in warnings:
        print(f"WARNING: {w}")
    if not records:
        raise SystemExit(
            f"0 verified records in {args.drafts}: set \"verified\": true on the reviewed questions first "
            f"({sum(1 for d in drafts if d.get('verified') is True)} of {len(drafts)} drafts are verified).")

    Path(args.out_json).write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(args.out_yaml).write_text(yaml.safe_dump({
        "dataset_path": args.out_json,
        "working_dir": "outputs/vi_ablation/full",
        "dataset_name": "sach_vi_qa",
    }, allow_unicode=True), encoding="utf-8")
    print(f"{len(records)} records -> {args.out_json}, {args.out_yaml}")


if __name__ == "__main__":
    main()
