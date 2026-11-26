"""Aggregate ablation results into report.md / report.csv (spec §6.2).

Usage: python -m Scripts.vi_eval.report --out outputs/vi_ablation [--c1-length]
"""
import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Tuple

from Eval.utils.vi_eval import paired_bootstrap_ci
from Scripts.vi_eval.evaluate import DEFAULT_DATASET_NAME

QTYPES = ["single", "multi", "global", "unanswerable"]
GROUPS = ["all"] + QTYPES
METRICS = {"em": "em", "f1": "f1", "judge": "judge_correct"}
VARIANT_ORDER = ["full", "no_c1", "no_c2", "no_c3", "baseline"]
C4_PATTERNS = {
    "rate_limit_retries": re.compile(r"Rate limited \(429\)"),
    "ollama_fallbacks": re.compile(r"Falling back to Ollama"),
    "skipped_steps": re.compile(r"(WARNING|ERROR).*\b(skip|skipping|skipped|bỏ qua)\b", re.IGNORECASE),
}


def _pct(values) -> float:
    values = [float(v) for v in values]
    return round(100 * sum(values) / len(values), 1) if values else float("nan")


def _ordered(evals: Dict[str, list]) -> List[str]:
    return [v for v in VARIANT_ORDER if v in evals] + sorted(v for v in evals if v not in VARIANT_ORDER)


def accuracy_rows(evals: Dict[str, List[dict]]) -> List[dict]:
    rows = []
    for variant in _ordered(evals):
        recs = evals[variant]
        row = {"variant": variant, "n": len(recs)}
        for group in GROUPS:
            subset = recs if group == "all" else [r for r in recs if r["question_type"] == group]
            for name, key in METRICS.items():
                row[f"{name}_{group}"] = _pct(r[key] for r in subset)
        rows.append(row)
    return rows


def bootstrap_rows(evals: Dict[str, List[dict]], ref: str = "full") -> List[dict]:
    if ref not in evals:
        return []
    ref_map = {(r["doc_uuid"], r["question"]): float(r["judge_correct"]) for r in evals[ref]}
    rows = []
    for variant in _ordered(evals):
        if variant == ref:
            continue
        other = {(r["doc_uuid"], r["question"]): float(r["judge_correct"]) for r in evals[variant]}
        keys = sorted(set(ref_map) & set(other))
        if not keys:
            continue
        point, lo, hi = paired_bootstrap_ci([ref_map[k] for k in keys], [other[k] for k in keys])
        rows.append({"variant": variant, "delta": round(100 * point, 1), "lo": round(100 * lo, 1),
                     "hi": round(100 * hi, 1), "n": len(keys)})
    return rows


def not_found_rate(recs: List[dict]) -> float:
    return _pct(r["not_found"] for r in recs if r["question_type"] != "unanswerable")


def completion_row(recs: List[dict], n_expected: int) -> dict:
    answered = sum(1 for r in recs if r.get("has_output"))
    return {"answered": answered, "expected": n_expected,
            "rate": round(100 * answered / n_expected, 1) if n_expected else float("nan")}


def c4_log_counts(variant_dir: Path) -> dict:
    counts = {name: 0 for name in C4_PATTERNS}
    for log_file in Path(variant_dir).glob("*/logs/*.log"):
        for line in log_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            for name, pattern in C4_PATTERNS.items():
                if pattern.search(line):
                    counts[name] += 1
    return counts


def _sum_key(obj, key: str) -> int:
    if isinstance(obj, dict):
        return sum(int(v) if k == key and isinstance(v, (int, float)) else _sum_key(v, key) for k, v in obj.items())
    if isinstance(obj, list):
        return sum(_sum_key(v, key) for v in obj)
    return 0


def cost_row(variant_dir: Path, dataset_name: str) -> dict:
    index_time = index_tokens = rag_tokens = 0
    rag_time = 0.0
    for stats_file in Path(variant_dir).glob("*/indexing_stats.json"):
        stats = json.loads(stats_file.read_text(encoding="utf-8"))
        index_time += float(stats.get("build_tree_time", 0)) + float(stats.get("build_kg_time", 0))
        index_tokens += _sum_key(stats.get("token_stage_history", {}), "total_tokens")
    for cost_file in Path(variant_dir).glob(f"*/eval_{dataset_name}_gbc*/token_cost.json"):
        cost = json.loads(cost_file.read_text(encoding="utf-8"))
        rag_tokens += _sum_key(cost.get("rag_cost", {}), "total_tokens")
        rag_time += float(cost.get("time", 0))
    return {"index_time_s": round(index_time, 1), "index_tokens": index_tokens,
            "rag_time_s": round(rag_time, 1), "rag_tokens": rag_tokens}


def md_table(headers: List[str], rows: List[list]) -> str:
    def fmt(v):
        return "–" if isinstance(v, float) and math.isnan(v) else str(v)
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def c1_length_stats(variant_dir: Path) -> dict:
    """Average embedded-text length for TEXT nodes with C1 on vs off (needs tree.pkl)."""
    from Core.Index.Tree import DocumentTree, NodeType
    from Core.pipelines.vdb_index import enrich_node_content

    on, off = [], []
    for tree_path in Path(variant_dir).glob("*/tree.pkl"):
        tree = DocumentTree.load_from_file(str(tree_path))
        for node in tree.get_nodes(hasRoot=False):
            if node.type == NodeType.TEXT:
                on.append(len(enrich_node_content(node, tree, True)))
                off.append(len(enrich_node_content(node, tree, False)))
    avg = lambda xs: round(sum(xs) / len(xs), 1) if xs else float("nan")
    return {"avg_chars_c1_on": avg(on), "avg_chars_c1_off": avg(off)}


def build_report(out_root: Path, with_c1_length: bool = False) -> Tuple[str, List[dict]]:
    out_root = Path(out_root)
    configs = out_root / "configs"
    active = configs / "active_dataset.txt"  # written by run_ablation.Runner.prepare
    if active.exists():
        dataset_file = configs / active.read_text(encoding="utf-8").strip()
    else:
        candidates = sorted(configs.glob("*.json"))
        dataset_file = candidates[0] if candidates else None
    n_expected = len(json.loads(dataset_file.read_text(encoding="utf-8"))) if dataset_file else 0

    evals = {}
    for eval_file in sorted(out_root.glob("*/eval_vi.json")):
        evals[eval_file.parent.name] = json.loads(eval_file.read_text(encoding="utf-8"))
    variants = _ordered(evals)

    acc = accuracy_rows(evals)
    headers = ["variant", "n"] + [f"{m}_{g}" for g in GROUPS for m in METRICS]
    parts = ["# PolyBookRAG — Kết quả ablation tiếng Việt", "",
             "## 1. Độ chính xác (%)", "",
             md_table(headers, [[row[h] for h in headers] for row in acc]), ""]

    boot = bootstrap_rows(evals)
    parts += ["## 2. Δ Judge-Acc so với `full` (paired bootstrap, 95% CI, điểm %)", "",
              md_table(["variant", "Δ (full − variant)", "CI low", "CI high", "n"],
                       [[r["variant"], r["delta"], r["lo"], r["hi"], r["n"]] for r in boot]),
              "", "Khoảng tin cậy chứa 0 nghĩa là chưa đủ bằng chứng để kết luận có khác biệt.", ""]

    parts += ["## 3. Tỷ lệ \"không tìm thấy\" trên câu trả lời được (%)", "",
              md_table(["variant", "not_found"], [[v, not_found_rate(evals[v])] for v in variants]), ""]

    costs = {v: cost_row(out_root / v, DEFAULT_DATASET_NAME) for v in variants}
    parts += ["## 4. Chi phí", "",
              "Chi phí offline của biến thể con chỉ tính phần build thêm so với biến thể cha (spec §5.2).", "",
              md_table(["variant", "index_time_s", "index_tokens", "rag_time_s", "rag_tokens",
                        "tokens/câu", "giây/câu"],
                       [[v, *costs[v].values(),
                         round(costs[v]["rag_tokens"] / max(len(evals[v]), 1)),
                         round(costs[v]["rag_time_s"] / max(len(evals[v]), 1), 1)] for v in variants]), ""]
    if with_c1_length and (out_root / "full").exists():
        stats = c1_length_stats(out_root / "full")
        parts += [md_table(["avg_chars_c1_on", "avg_chars_c1_off"], [list(stats.values())]), ""]

    completion = {v: completion_row(evals[v], n_expected) for v in variants}
    c4 = {v: c4_log_counts(out_root / v) for v in variants}
    parts += ["## 5. C4 — hoàn thành và chịu lỗi", "",
              md_table(["variant", "answered", "expected", "rate_%", *C4_PATTERNS],
                       [[v, *completion[v].values(), *c4[v].values()] for v in variants]), ""]
    status_file = out_root / "run_status.json"
    if status_file.exists():
        status = json.loads(status_file.read_text(encoding="utf-8"))
        failed = [f"{v}:{s} ({d['detail']})" for v, steps in status.items() for s, d in steps.items()
                  if d["status"] in ("failed", "skipped")]
        parts += ["Bước lỗi/bỏ qua trong runner: " + (", ".join(failed) if failed else "không có"), ""]

    csv_rows = []
    for row in acc:
        v = row["variant"]
        csv_rows.append({**row, "not_found": not_found_rate(evals[v]), **costs[v],
                         **{f"completion_{k}": val for k, val in completion[v].items()}, **c4[v]})
    return "\n".join(parts), csv_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="outputs/vi_ablation")
    parser.add_argument("--c1-length", action="store_true", help="Also compute C1 text-length overhead")
    args = parser.parse_args()
    out_root = Path(args.out)
    markdown, rows = build_report(out_root, with_c1_length=args.c1_length)
    (out_root / "report.md").write_text(markdown, encoding="utf-8")
    if rows:
        with open(out_root / "report.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    print(f"Wrote {out_root / 'report.md'} and {out_root / 'report.csv'}")


if __name__ == "__main__":
    main()
