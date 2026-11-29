"""Run the 5 PolyBookRAG ablation variants with index reuse (spec §5).

Run from repo root:
  python -m Scripts.vi_eval.run_ablation -c config/gbc.yaml --dataset cfg/sach_vi_qa_dataset.json
  python -m Scripts.vi_eval.run_ablation ... --dry-run
  # build trees only (book selection step):
  python -m Scripts.vi_eval.run_ablation -c config/gbc.yaml --dataset cfg/sach_dataset.json --variants full --stages tree
"""
import argparse
import copy
import fnmatch
import json
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

import yaml

from Core.configs.polybook_config import PolyBookConfig
from Scripts.vi_eval.evaluate import DEFAULT_DATASET_NAME

VARIANT_FLAGS: Dict[str, PolyBookConfig] = {
    "full": PolyBookConfig(),
    "no_c1": PolyBookConfig(c1_enrich_context=False),
    "no_c2": PolyBookConfig(c2_language_sync=False),
    "no_c3": PolyBookConfig(c3_robust_retrieval=False),
    "baseline": PolyBookConfig(
        c1_enrich_context=False, c2_language_sync=False, c3_robust_retrieval=False
    ),
}


@dataclass(frozen=True)
class BuildStep:
    variant: str
    parent: Optional[str]
    rebuild: tuple  # artifact groups deleted after copying from parent
    index_stage: str


BUILD_ORDER: List[BuildStep] = [
    BuildStep("full", None, (), "all"),
    BuildStep("no_c1", "full", ("vdb",), "vdb"),
    BuildStep("no_c3", "full", ("graph", "vdb"), "all"),
    BuildStep("no_c2", "full", ("tree", "graph", "vdb"), "all"),
    BuildStep("baseline", "no_c2", ("graph", "vdb"), "all"),
]

# Always removed from a copied doc dir: parent's RAG results, stats, logs, config snapshot.
ALWAYS_CLEAN = ("eval_*", "indexing_stats.json", "logs", "run_config.yaml")
DATASET_NAME = DEFAULT_DATASET_NAME  # dataset_name in the generated dataset YAML; names the eval_<name>_gbc_<variant> dirs
ACTIVE_DATASET_FILE = "active_dataset.txt"


def artifact_patterns(group: str, vdb_dir_name: str) -> List[str]:
    if group == "tree":
        return ["tree.pkl", "tree.json"]
    if group == "graph":
        return ["graph_data*.json", "kg_extractor_res", "kg_vdb", "kg_vdb_*"]
    if group == "vdb":
        return [Path(vdb_dir_name).name, "vdb_processing_status.json",
                "mm_embeddings.npy", "mm_node_metadata.json"]
    raise ValueError(f"unknown artifact group {group!r}")


def clean_artifacts(doc_dir: Path, groups, vdb_dir_name: str) -> List[str]:
    patterns = list(ALWAYS_CLEAN)
    for group in groups:
        patterns += artifact_patterns(group, vdb_dir_name)
    removed = []
    for child in sorted(Path(doc_dir).iterdir()):
        if any(fnmatch.fnmatch(child.name, p) for p in patterns):
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
            removed.append(child.name)
    return removed


def index_complete(doc_dir: Path, vdb_dir_name: str) -> bool:
    doc_dir = Path(doc_dir)
    return (
        (doc_dir / "tree.pkl").exists()
        and any(doc_dir.glob("graph_data*.json"))
        and (doc_dir / Path(vdb_dir_name).name).exists()
    )


def seed_from_parent(parent_doc: Path, child_doc: Path, groups, vdb_dir_name: str) -> str:
    """Copy the parent's doc dir once, then delete artifacts the child must rebuild."""
    child_doc = Path(child_doc)
    if child_doc.exists():
        return "exists"
    tmp = child_doc.with_name(child_doc.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(parent_doc, tmp)
    clean_artifacts(tmp, groups, vdb_dir_name)
    tmp.rename(child_doc)
    return "seeded"


def variant_system_config(base: dict, flags: PolyBookConfig) -> dict:
    cfg = copy.deepcopy(base)
    cfg["polybook"] = flags.model_dump()
    if isinstance(cfg.get("rag"), dict):
        cfg["rag"].pop("enrich_context", None)
    return cfg


def filter_dataset(items: list, docs: Optional[List[str]], max_q: Optional[int]) -> list:
    out, per_doc = [], {}
    for item in items:
        doc = item["doc_uuid"]
        if docs and doc not in docs:
            continue
        if max_q is not None and per_doc.get(doc, 0) >= max_q:
            continue
        per_doc[doc] = per_doc.get(doc, 0) + 1
        out.append(item)
    return out


def main_cmd(cfg_path, ds_path, *tail) -> List[str]:
    # --num 1 --nsplit 1 is mandatory: main.py defaults to split 2/2 (second half only).
    return [sys.executable, "main.py", "-c", str(cfg_path), "-d", str(ds_path),
            "--num", "1", "--nsplit", "1", *tail]


def index_args(stage: str) -> List[str]:
    # vdb stage must not resume: main.py treats an existing kg_vdb as "vdb done".
    return ["index", "--stage", stage] + (["--no-resume"] if stage == "vdb" else [])


class Runner:
    def __init__(self, base_cfg_path, dataset_path, out_root, variants: List[str],
                 docs: Optional[List[str]], max_q: Optional[int], dry_run: bool,
                 judge_factory: Optional[Callable] = None, executor: Callable = subprocess.run):
        self.base_cfg_path = Path(base_cfg_path)
        self.dataset_path = Path(dataset_path)
        self.out = Path(out_root)
        self.variants = variants
        self.docs_filter = docs
        self.max_q = max_q
        self.dry_run = dry_run
        self.judge_factory = judge_factory
        self.executor = executor
        self.lines: List[str] = []
        self.status_path = self.out / "run_status.json"
        self.status: Dict[str, Dict[str, dict]] = {}

    # ---- bookkeeping ----
    def log(self, msg: str) -> None:
        self.lines.append(msg)
        print(msg, flush=True)

    def record(self, variant: str, step: str, status: str, detail: str = "", seconds: float = 0.0) -> None:
        self.status.setdefault(variant, {})[step] = {
            "status": status, "detail": detail, "seconds": round(seconds, 1),
            "at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        if self.dry_run:  # a dry run is a pure plan: never persist status
            return
        self.status_path.parent.mkdir(parents=True, exist_ok=True)
        self.status_path.write_text(json.dumps(self.status, ensure_ascii=False, indent=2), encoding="utf-8")

    def _forget(self, variant: str, step: str) -> None:
        """Drop a recorded step (e.g. an old failed/skipped seed) once it no longer applies."""
        self.status.get(variant, {}).pop(step, None)

    def cfg_path(self, variant: str) -> Path:
        return self.out / "configs" / f"{variant}.yaml"

    def ds_yaml_path(self, variant: str) -> Path:
        return self.out / "configs" / f"{variant}_dataset.yaml"

    # ---- setup ----
    def prepare(self) -> None:
        if not self.dry_run and self.status_path.exists():
            self.status = json.loads(self.status_path.read_text(encoding="utf-8"))
        base = yaml.safe_load(self.base_cfg_path.read_text(encoding="utf-8")) or {}
        self.vdb_dir_name = (base.get("vdb") or {}).get("vdb_dir_name", "./chroma_db")
        items = json.loads(self.dataset_path.read_text(encoding="utf-8"))
        items = filter_dataset(items, self.docs_filter, self.max_q)
        if not items:
            raise SystemExit(
                f"No questions to run from {self.dataset_path} (docs filter: {self.docs_filter or 'all'}). "
                "If this is the QA dataset, no draft is marked verified=true yet: review the drafts, "
                "then rerun finalize_qa.")
        self.docs = sorted({i["doc_uuid"] for i in items})
        self.dataset_name = DATASET_NAME

        configs = self.out / "configs"
        configs.mkdir(parents=True, exist_ok=True)
        self.filtered_dataset = configs / self.dataset_path.name
        self.filtered_dataset.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
        # report.py reads this to know which dataset the eval_* dirs belong to.
        (configs / ACTIVE_DATASET_FILE).write_text(self.dataset_path.name, encoding="utf-8")
        for variant in self.variants:
            self.cfg_path(variant).write_text(
                yaml.safe_dump(variant_system_config(base, VARIANT_FLAGS[variant]), allow_unicode=True),
                encoding="utf-8")
            self.ds_yaml_path(variant).write_text(yaml.safe_dump({
                "dataset_path": str(self.filtered_dataset),
                "working_dir": str(self.out / variant),
                "dataset_name": DATASET_NAME,
            }, allow_unicode=True), encoding="utf-8")
        self.log(f"Prepared {len(self.variants)} variants, {len(self.docs)} docs, {len(items)} questions in {self.out}")

    # ---- execution ----
    def execute(self, variant: str, step: str, cmd: List[str]) -> bool:
        self.log(f"[{variant}:{step}] " + " ".join(cmd))
        if self.dry_run:
            self.record(variant, step, "dry-run")
            return True
        start = time.time()
        try:
            proc = self.executor(cmd)
        except Exception as exc:
            self.log(f"[{variant}:{step}] FAILED to execute: {exc}")
            self.record(variant, step, "failed", str(exc), time.time() - start)
            return False
        ok = getattr(proc, "returncode", 1) == 0
        self.record(variant, step, "ok" if ok else "failed",
                    f"returncode={getattr(proc, 'returncode', None)}", time.time() - start)
        return ok

    def seed(self, step: BuildStep) -> bool:
        """Seed child doc dirs from the parent; False if any doc could not be seeded."""
        all_ok = True
        for doc in self.docs:
            parent_doc = self.out / step.parent / doc
            child_doc = self.out / step.variant / doc
            if child_doc.exists():
                self._forget(step.variant, f"seed:{doc}")  # a stale "skipped" from an earlier attempt
                continue
            if not self.dry_run and not index_complete(parent_doc, self.vdb_dir_name):
                self.log(f"skip seed {step.variant}/{doc}: parent {step.parent} index incomplete")
                self.record(step.variant, f"seed:{doc}", "skipped", "parent index incomplete")
                all_ok = False
                continue
            self.log(f"seed {step.variant}/{doc} from {step.parent} (rebuild {', '.join(step.rebuild)})")
            if not self.dry_run:
                (self.out / step.variant).mkdir(parents=True, exist_ok=True)
                seed_from_parent(parent_doc, child_doc, step.rebuild, self.vdb_dir_name)
                self._forget(step.variant, f"seed:{doc}")
        return all_ok

    def _only_vdb_missing(self, variant: str, doc: str) -> bool:
        d = self.out / variant / doc
        return ((d / "tree.pkl").exists() and any(d.glob("graph_data*.json"))
                and not (d / Path(self.vdb_dir_name).name).exists())

    def _incomplete_docs(self, variant: str, check) -> List[str]:
        return [d for d in self.docs if not check(self.out / variant / d)]

    def run(self, stages: List[str]) -> None:
        if not hasattr(self, "docs"):
            raise RuntimeError("call prepare() before run()")
        for step in BUILD_ORDER:
            if step.variant not in self.variants:
                continue
            variant = step.variant
            cfg, ds = self.cfg_path(variant), self.ds_yaml_path(variant)
            if "tree" in stages:
                if step.parent is None:
                    ok = self.execute(variant, "tree", main_cmd(cfg, ds, *index_args("tree")))
                    if ok and not self.dry_run:
                        missing = self._incomplete_docs(variant, lambda d: (d / "tree.pkl").exists())
                        if missing:
                            self.record(variant, "tree", "failed",
                                        "missing tree.pkl for docs: " + ", ".join(missing))
                            ok = False
                    if not ok:
                        self.log(f"[{variant}] tree failed; skipping remaining stages")
                        continue
                else:
                    self.log(f"[{variant}] tree stage only applies to root variants (seeded from {step.parent})")
            if "index" in stages:
                if step.parent:
                    parent_status = self.status.get(step.parent, {}).get("index", {}).get("status")
                    seeded = self.seed(step)
                    reason = None
                    if parent_status in ("failed", "skipped"):
                        reason = f"parent {step.parent} index {parent_status}"
                    elif not seeded:
                        reason = f"could not seed from {step.parent} (parent index incomplete)"
                    if reason:
                        self.log(f"[{variant}:index] skipped: {reason}")
                        self.record(variant, "index", "skipped", reason)
                        continue
                ok = self.execute(variant, "index", main_cmd(cfg, ds, *index_args(step.index_stage)))
                if ok and not self.dry_run:
                    missing = self._incomplete_docs(
                        variant, lambda d: index_complete(d, self.vdb_dir_name))
                    # main.py treats "tree + graph (+ kg_vdb)" as a finished "all" stage, so a run killed while the
                    # tree vector DB was being built is skipped on resume. Rebuild just that stage for those docs.
                    vdb_only = [d for d in missing if self._only_vdb_missing(variant, d)]
                    if vdb_only and step.index_stage != "vdb":
                        self.log(f"[{variant}:index] vector DB missing for {', '.join(vdb_only)}; rebuilding it")
                        self.execute(variant, "index:vdb-retry", main_cmd(cfg, ds, *index_args("vdb")))
                        missing = self._incomplete_docs(
                            variant, lambda d: index_complete(d, self.vdb_dir_name))
                    if missing:
                        self.log(f"[{variant}:index] incomplete index for docs: {', '.join(missing)}")
                        self.record(variant, "index", "failed",
                                    "incomplete index for docs: " + ", ".join(missing))
                        ok = False
                if not ok:
                    self.log(f"[{variant}] index not usable; skipping rag/eval")
                    continue
            if "rag" in stages:
                self.execute(variant, "rag", main_cmd(cfg, ds, "rag", "--query_workers", "1"))
            if "eval" in stages:
                self.evaluate(variant)

    def evaluate(self, variant: str) -> None:
        self.log(f"[{variant}:eval] judge + score -> {self.out / variant / 'eval_vi.json'}")
        if self.dry_run:
            self.record(variant, "eval", "dry-run")
            return
        from Scripts.vi_eval.evaluate import evaluate_variant

        start = time.time()
        try:
            judge = self.judge_factory(self.out / "judge_cache.json")
            evaluate_variant(self.out / variant, self.dataset_name, judge)
            self.record(variant, "eval", "ok", seconds=time.time() - start)
        except Exception as exc:
            self.log(f"[{variant}:eval] FAILED: {exc}")
            self.record(variant, "eval", "failed", str(exc), time.time() - start)


def _groq_judge_factory(model: str) -> Callable:
    def factory(cache_path):
        from Eval.utils.openai_json import GROQ_BASE_URL, make_client
        from Eval.utils.vi_judge import VietnameseJudge

        return VietnameseJudge(make_client(GROQ_BASE_URL, "GROQ_API_KEY"), model, cache_path)
    return factory


def parse_args(argv=None):
    from Eval.utils.vi_judge import DEFAULT_JUDGE_MODEL

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-c", "--config", default="config/gbc.yaml")
    p.add_argument("--dataset", default="cfg/sach_vi_qa_dataset.json")
    p.add_argument("--out", default="outputs/vi_ablation")
    p.add_argument("--variants", default="all", help="all or comma list of " + ",".join(VARIANT_FLAGS))
    p.add_argument("--docs", default="all", help="all or comma list of doc_uuid")
    p.add_argument("--max-questions-per-doc", type=int, default=None)
    p.add_argument("--stages", default="index,rag,eval", help="comma list of tree,index,rag,eval")
    p.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    if not Path("main.py").exists():
        sys.exit("Run this from the repository root (main.py not found in the current directory).")
    args = parse_args(argv)
    variants = list(VARIANT_FLAGS) if args.variants == "all" else args.variants.split(",")
    unknown = set(variants) - set(VARIANT_FLAGS)
    if unknown:
        sys.exit(f"Unknown variants: {sorted(unknown)}")
    docs = None if args.docs == "all" else args.docs.split(",")
    runner = Runner(args.config, args.dataset, args.out, variants, docs,
                    args.max_questions_per_doc, args.dry_run,
                    judge_factory=_groq_judge_factory(args.judge_model))
    runner.prepare()
    runner.run(args.stages.split(","))


if __name__ == "__main__":
    main()
