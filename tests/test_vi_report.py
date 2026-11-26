import json
import math
from pathlib import Path

from Scripts.vi_eval.report import (
    accuracy_rows,
    bootstrap_rows,
    build_report,
    c4_log_counts,
    completion_row,
    cost_row,
    md_table,
    not_found_rate,
    offline_rows,
    VARIANT_PARENTS,
)
from Scripts.vi_eval.run_ablation import BUILD_ORDER


def _rec(qtype, em, f1, judge, not_found=False, q="q", doc="book", has_output=True):
    return {"question": q, "doc_uuid": doc, "question_type": qtype, "em": em, "f1": f1,
            "judge_correct": judge, "not_found": not_found, "has_output": has_output}


EVALS = {
    "full": [_rec("single", 1.0, 1.0, True, q="a"), _rec("multi", 0.0, 0.5, True, q="b"),
             _rec("unanswerable", 1.0, 1.0, True, q="c")],
    "baseline": [_rec("single", 0.0, 0.0, False, True, q="a"), _rec("multi", 0.0, 0.5, False, q="b"),
                 _rec("unanswerable", 1.0, 1.0, True, q="c")],
}


def test_accuracy_rows():
    rows = {r["variant"]: r for r in accuracy_rows(EVALS)}
    assert rows["full"]["judge_all"] == 100.0
    assert rows["baseline"]["judge_all"] == 33.3
    assert rows["full"]["f1_multi"] == 50.0
    assert math.isnan(rows["full"]["em_global"])


def test_bootstrap_rows_skip_reference():
    rows = bootstrap_rows(EVALS, ref="full")
    assert [r["variant"] for r in rows] == ["baseline"]
    assert rows[0]["delta"] == 66.7 and rows[0]["n"] == 3
    assert rows[0]["lo"] <= rows[0]["delta"] <= rows[0]["hi"]


def test_not_found_and_completion():
    assert not_found_rate(EVALS["baseline"]) == 50.0
    assert completion_row(EVALS["full"] + [_rec("single", 0, 0, False, has_output=False)], 5) == {
        "answered": 3, "expected": 5, "rate": 60.0}


def test_c4_log_counts(tmp_path):
    # Message texts copied verbatim from Core/ sources.
    logs = tmp_path / "book" / "logs"
    logs.mkdir(parents=True)
    P = "2026-01-01 00:00:00,000 - "
    (logs / "run_1.log").write_text(
        P + "Core.provider.llm - WARNING - Rate limited (429). Waiting 30s then retrying (1/5).\n"
        + P + "Core.provider.llm - WARNING - Primary LLM unavailable/rate-limited. Falling back to Ollama for completion.\n"
        + P + "Core.pipelines.kg_extractor - ERROR - Step 1 LLM call failed for node n1: boom\n"
        + P + "Core.pipelines.kg_extractor - ERROR - LLM call failed for batch 2 of node n1: boom\n"
        + P + "Core.pipelines.kg_refiner - ERROR - LLM call failed: boom\n"
        + P + "Core.pipelines.kg_refiner - ERROR - Failed to refine entity X: boom\n"
        + P + "Core.pipelines.tree_node_summary - WARNING - Failed to generate summary for node 3.\n"
        + P + "root - ERROR - Max retries reached, returning empty response.\n"
        + P + "Core.provider.vlm - ERROR - Max retries reached for VLM.generate.\n"
        + P + "Core.pipelines.pdf_refiner - ERROR - LLM error: boom\n"
        + P + "Core.inference - WARNING - Skipping item 4 due to missing 'question' field.\n"
        + P + "main - INFO - Failed to generate summary for node 9 (info, ignored)\n"
        + P + "main - INFO - nothing to see\n", encoding="utf-8")
    assert c4_log_counts(tmp_path) == {"rate_limit_retries": 1, "ollama_fallbacks": 1,
                                       "failed_steps": 8, "skipped_steps": 1}


def test_variant_parents_match_build_order():
    assert VARIANT_PARENTS == {s.variant: s.parent for s in BUILD_ORDER}


def test_offline_rows(tmp_path):
    doc = tmp_path / "full" / "book"
    doc.mkdir(parents=True)
    (doc / "indexing_stats.json").write_text(json.dumps(
        {"build_tree_time": 100.0, "build_kg_time": 50.5,
         "token_stage_history": {
             "stage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
             "stage2": {"prompt_tokens": 4, "completion_tokens": 5, "total_tokens": 9}}}))
    (tmp_path / "no_c1" / "book").mkdir(parents=True)
    rows = offline_rows(tmp_path, ["full", "no_c1"])
    assert rows[0] == {"variant": "full", "parent": "–", "doc": "book", "tree_time_s": 100.0,
                       "kg_time_s": 50.5, "tokens_total": 12, "tokens_by_stage": "stage=3; stage2=9"}
    assert rows[1] == {"variant": "no_c1", "parent": "full", "doc": "book", "tree_time_s": 0.0,
                       "kg_time_s": 0.0, "tokens_total": 0, "tokens_by_stage": "–"}


def test_cost_row(tmp_path):
    doc = tmp_path / "book"
    (doc / "eval_ds_gbc_standard").mkdir(parents=True)
    (doc / "eval_ds_gbc_standard" / "token_cost.json").write_text(json.dumps(
        {"rag_cost": {"total_tokens": 1000}, "time": 20.0}))
    (doc / "indexing_stats.json").write_text(json.dumps(
        {"build_tree_time": 100.0, "build_kg_time": 50.0,
         "token_stage_history": {"tree": {"total_tokens": 300}, "kg": {"total_tokens": 700}}}))
    assert cost_row(tmp_path, "ds") == {"index_time_s": 150.0, "index_tokens": 1000,
                                        "rag_time_s": 20.0, "rag_tokens": 1000}


def test_md_table():
    assert md_table(["a", "b"], [[1, 2.5]]) == "| a | b |\n|---|---|\n| 1 | 2.5 |"


def test_build_report(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "sach_vi_qa_dataset.json").write_text(json.dumps([{"question": "a"}] * 3))
    for variant, recs in EVALS.items():
        (tmp_path / variant).mkdir()
        (tmp_path / variant / "eval_vi.json").write_text(json.dumps(recs))
    markdown, csv_rows = build_report(tmp_path)
    assert "## 1. Độ chính xác" in markdown and "baseline" in markdown
    assert {r["variant"] for r in csv_rows} == {"full", "baseline"}
    assert "| variant | parent |" in markdown
    assert "## 4b. Chi phí offline theo sách và stage" in markdown
    assert "failed_steps | skipped_steps" in markdown
    assert all("failed_steps" in r for r in csv_rows)
