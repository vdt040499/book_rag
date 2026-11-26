"""Judge + score one ablation variant.

Usage (from repo root):
  GROQ_API_KEY=... python -m Scripts.vi_eval.evaluate --variant-dir outputs/vi_ablation/full
"""
import argparse
import json
from pathlib import Path
from typing import List

from Eval.utils.vi_eval import evaluate_items

DEFAULT_DATASET_NAME = "sach_vi_qa"


def collect_results(variant_dir: Path, dataset_name: str) -> List[dict]:
    pattern = f"*/eval_{dataset_name}_gbc*/final_results.json"
    paths = sorted(Path(variant_dir).glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No results found in {variant_dir} matching pattern {pattern}")
    items: List[dict] = []
    for path in paths:
        items.extend(json.loads(path.read_text(encoding="utf-8")))
    return items


def evaluate_variant(variant_dir: Path, dataset_name: str, judge) -> Path:
    records = evaluate_items(collect_results(variant_dir, dataset_name), judge)
    out = Path(variant_dir) / "eval_vi.json"
    out.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def main():
    from Eval.utils.openai_json import GROQ_BASE_URL, make_client
    from Eval.utils.vi_judge import DEFAULT_JUDGE_MODEL, VietnameseJudge

    parser = argparse.ArgumentParser()
    parser.add_argument("--variant-dir", required=True)
    parser.add_argument("--dataset-name", default=DEFAULT_DATASET_NAME)
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    args = parser.parse_args()

    variant_dir = Path(args.variant_dir)
    judge = VietnameseJudge(
        client=make_client(GROQ_BASE_URL, "GROQ_API_KEY"),
        model=args.judge_model,
        cache_path=variant_dir.parent / "judge_cache.json",
    )
    print(evaluate_variant(variant_dir, args.dataset_name, judge))


if __name__ == "__main__":
    main()
