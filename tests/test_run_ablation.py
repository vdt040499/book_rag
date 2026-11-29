import json
from pathlib import Path
from types import SimpleNamespace

import yaml

from Scripts.vi_eval.run_ablation import (
    BUILD_ORDER,
    VARIANT_FLAGS,
    Runner,
    clean_artifacts,
    filter_dataset,
    index_args,
    index_complete,
    seed_from_parent,
    variant_system_config,
)


def test_build_order_parents_first_and_flags_cover_all():
    seen = set()
    for step in BUILD_ORDER:
        assert step.parent is None or step.parent in seen
        seen.add(step.variant)
    assert seen == set(VARIANT_FLAGS)
    assert VARIANT_FLAGS["baseline"].model_dump() == {
        "c1_enrich_context": False, "c2_language_sync": False, "c3_robust_retrieval": False, "language": "vi"}


def _make_doc(root: Path) -> Path:
    doc = root / "book"
    (doc / "text").mkdir(parents=True)
    (doc / "text" / "book_merged_content.json").write_text("{}")
    for name in ["tree.pkl", "tree.json", "graph_data.json", "indexing_stats.json",
                 "run_config.yaml", "vdb_processing_status.json"]:
        (doc / name).write_text("x")
    for name in ["kg_extractor_res", "kg_vdb", "Tree_vdb", "eval_sach_vi_qa_gbc_standard", "logs"]:
        (doc / name).mkdir()
    return doc


def test_clean_artifacts_keeps_mineru_and_tree(tmp_path):
    doc = _make_doc(tmp_path)
    clean_artifacts(doc, ("graph", "vdb"), "Tree_vdb")
    assert sorted(p.name for p in doc.iterdir()) == ["text", "tree.json", "tree.pkl"]


def test_clean_artifacts_tree_group(tmp_path):
    doc = _make_doc(tmp_path)
    clean_artifacts(doc, ("tree", "graph", "vdb"), "Tree_vdb")
    assert sorted(p.name for p in doc.iterdir()) == ["text"]


def test_seed_from_parent_and_index_complete(tmp_path):
    parent = _make_doc(tmp_path / "full")
    assert index_complete(parent, "Tree_vdb")
    child = tmp_path / "no_c1" / "book"
    child.parent.mkdir()
    assert seed_from_parent(parent, child, ("vdb",), "Tree_vdb") == "seeded"
    assert (child / "graph_data.json").exists() and not (child / "Tree_vdb").exists()
    assert not index_complete(child, "Tree_vdb")
    assert seed_from_parent(parent, child, ("vdb",), "Tree_vdb") == "exists"
    assert (parent / "Tree_vdb").exists()


def test_variant_system_config_does_not_mutate_base():
    base = {"rag": {"strategy": "gbc", "enrich_context": True}, "llm": {"model_name": "x"}}
    out = variant_system_config(base, VARIANT_FLAGS["no_c2"])
    assert out["polybook"] == {"c1_enrich_context": True, "c2_language_sync": False, "c3_robust_retrieval": True,
                               "language": "vi"}
    assert "enrich_context" not in out["rag"]
    assert base["rag"]["enrich_context"] is True


def test_filter_dataset():
    items = [{"doc_uuid": d, "q": i} for d in ("a", "b") for i in range(4)]
    assert len(filter_dataset(items, None, None)) == 8
    assert [x["q"] for x in filter_dataset(items, ["b"], 2)] == [0, 1]


def test_index_args():
    assert index_args("all") == ["index", "--stage", "all"]
    assert index_args("vdb") == ["index", "--stage", "vdb", "--no-resume"]


def test_runner_dry_run(tmp_path):
    cfg = tmp_path / "gbc.yaml"
    cfg.write_text(yaml.safe_dump({"vdb": {"vdb_dir_name": "Tree_vdb"}, "rag": {"strategy": "gbc"}}))
    ds = tmp_path / "sach_vi_qa_dataset.json"
    ds.write_text(json.dumps([{"doc_uuid": "book", "doc_path": "data/sach/book.pdf", "question": "q"}]))
    executed = []
    runner = Runner(cfg, ds, tmp_path / "out", variants=list(VARIANT_FLAGS), docs=None, max_q=None,
                    dry_run=True, executor=lambda cmd: executed.append(cmd))
    runner.prepare()
    runner.run(["index", "rag"])
    assert executed == []
    log = "\n".join(runner.lines)
    assert "--num 1 --nsplit 1" in log
    assert "index --stage vdb --no-resume" in log
    assert "seed no_c1/book from full" in log
    assert "seed baseline/book from no_c2" in log
    written = yaml.safe_load((tmp_path / "out" / "configs" / "baseline.yaml").read_text())
    assert written["polybook"]["c2_language_sync"] is False
    ds_yaml = yaml.safe_load((tmp_path / "out" / "configs" / "baseline_dataset.yaml").read_text())
    assert ds_yaml["working_dir"].endswith("baseline")
    assert Path(ds_yaml["dataset_path"]).name == "sach_vi_qa_dataset.json"
    assert runner.status["full"]["index"]["status"] == "dry-run"
    assert not (tmp_path / "out" / "run_status.json").exists()
    assert (tmp_path / "out" / "configs" / "active_dataset.txt").read_text() == "sach_vi_qa_dataset.json"


def test_dry_run_leaves_existing_status_untouched(tmp_path):
    cfg = tmp_path / "gbc.yaml"
    cfg.write_text(yaml.safe_dump({"vdb": {"vdb_dir_name": "Tree_vdb"}, "rag": {"strategy": "gbc"}}))
    ds = tmp_path / "sach_vi_qa_dataset.json"
    ds.write_text(json.dumps([{"doc_uuid": "book", "doc_path": "data/sach/book.pdf", "question": "q"}]))
    out = tmp_path / "out"
    out.mkdir()
    real = '{"full": {"index": {"status": "done"}}}'
    (out / "run_status.json").write_text(real)
    runner = Runner(cfg, ds, out, variants=["full"], docs=None, max_q=None,
                    dry_run=True, executor=lambda cmd: None)
    runner.prepare()
    runner.run(["index"])
    assert (out / "run_status.json").read_text() == real
    assert runner.status["full"]["index"]["status"] == "dry-run"


# ---- non-dry-run gating (review fixes) ----
def _live_runner(tmp_path, variants, executor):
    cfg = tmp_path / "gbc.yaml"
    cfg.write_text(yaml.safe_dump({"vdb": {"vdb_dir_name": "Tree_vdb"}, "rag": {"strategy": "gbc"}}))
    ds = tmp_path / "sach_vi_qa_dataset.json"
    ds.write_text(json.dumps([{"doc_uuid": "book", "doc_path": "data/sach/book.pdf", "question": "q"}]))
    runner = Runner(cfg, ds, tmp_path / "out", variants=variants, docs=None, max_q=None,
                    dry_run=False, executor=executor)
    runner.prepare()
    return runner


def _recording_executor(calls, returncode=0, raise_for=None):
    def run(cmd):
        variant = Path(cmd[cmd.index("-c") + 1]).stem
        stage = "rag" if "rag" in cmd else cmd[cmd.index("--stage") + 1] if "--stage" in cmd else "?"
        kind = "rag" if "rag" in cmd else ("tree" if stage == "tree" else "index")
        calls.append((variant, kind))
        if raise_for and (variant, kind) == raise_for:
            raise OSError("boom")
        return SimpleNamespace(returncode=returncode)
    return run


def test_child_skipped_when_parent_index_incomplete(tmp_path):
    calls = []
    runner = _live_runner(tmp_path, ["no_c1"], _recording_executor(calls))
    runner.run(["index", "rag"])
    assert calls == []
    assert runner.status["no_c1"]["index"]["status"] == "skipped"
    assert "parent" in runner.status["no_c1"]["index"]["detail"]


def test_child_skipped_when_parent_index_failed(tmp_path):
    calls = []
    runner = _live_runner(tmp_path, ["full", "no_c1"], _recording_executor(calls))
    runner.run(["index", "rag"])
    assert runner.status["full"]["index"]["status"] == "failed"
    assert ("no_c1", "index") not in calls and ("no_c1", "rag") not in calls
    assert runner.status["no_c1"]["index"]["status"] == "skipped"


def test_incomplete_index_marked_failed_and_rag_skipped(tmp_path):
    calls = []
    runner = _live_runner(tmp_path, ["full"], _recording_executor(calls))
    runner.run(["index", "rag"])
    assert calls == [("full", "index")]
    st = runner.status["full"]["index"]
    assert st["status"] == "failed"
    assert st["detail"] == "incomplete index for docs: book"


def test_executor_exception_recorded_and_next_variant_runs(tmp_path):
    _make_doc(tmp_path / "out" / "full")
    calls = []
    runner = _live_runner(tmp_path, ["no_c1", "no_c3"],
                          _recording_executor(calls, raise_for=("no_c1", "index")))
    runner.run(["index"])
    assert runner.status["no_c1"]["index"]["status"] == "failed"
    assert "boom" in runner.status["no_c1"]["index"]["detail"]
    assert ("no_c3", "index") in calls


def test_tree_stage_only_for_root_variants(tmp_path):
    calls = []
    runner = _live_runner(tmp_path, ["full", "no_c1"], _recording_executor(calls))
    runner.run(["tree"])
    assert ("full", "tree") in calls
    assert not any(v == "no_c1" for v, _ in calls)
    assert any("tree stage only applies to root variants (seeded from full)" in l for l in runner.lines)


def test_run_before_prepare_raises(tmp_path):
    runner = Runner(tmp_path / "c.yaml", tmp_path / "d.json", tmp_path / "out", ["full"], None, None, True)
    try:
        runner.run(["index"])
    except RuntimeError as exc:
        assert "prepare()" in str(exc)
    else:
        raise AssertionError("expected RuntimeError")


def test_prepare_refuses_empty_dataset(tmp_path):
    import json
    import pytest

    base = tmp_path / "base.yaml"
    base.write_text("vdb: {}\n", encoding="utf-8")
    ds = tmp_path / "ds.json"
    ds.write_text(json.dumps([{"question": "q", "answer": "a", "doc_uuid": "x", "doc_path": "x.pdf"}]), encoding="utf-8")
    runner = Runner(base, ds, tmp_path / "out", ["full"], ["not-a-doc"], None, True)
    with pytest.raises(SystemExit) as exc:
        runner.prepare()
    assert "No questions" in str(exc.value)


def test_stale_seed_skip_is_cleared_after_successful_seed(tmp_path):
    from Scripts.vi_eval.run_ablation import BUILD_ORDER

    runner = _live_runner(tmp_path, ["full", "no_c1"], _recording_executor([]))
    step = next(s for s in BUILD_ORDER if s.variant == "no_c1")
    doc = runner.docs[0]
    # a complete parent index plus a stale "skipped" left by an earlier failed attempt
    parent = runner.out / "full" / doc
    (parent / "Tree_vdb").mkdir(parents=True)
    (parent / "tree.pkl").write_text("x")
    (parent / "graph_data.json").write_text("{}")
    runner.status.setdefault("no_c1", {})[f"seed:{doc}"] = {"status": "skipped", "detail": "parent index incomplete"}
    assert runner.seed(step) is True
    assert f"seed:{doc}" not in runner.status["no_c1"]


def test_missing_vector_db_is_rebuilt_with_the_vdb_stage(tmp_path):
    """Resume trap: tree + graph exist but Tree_vdb is missing, so the 'all' stage was skipped by main.py."""
    calls = []
    runner = _live_runner(tmp_path, ["full"], None)
    doc = runner.out / "full" / "book"
    doc.mkdir(parents=True)
    (doc / "tree.pkl").write_text("x")
    (doc / "graph_data.json").write_text("{}")

    def executor(cmd):
        stage = cmd[cmd.index("--stage") + 1] if "--stage" in cmd else "rag"
        calls.append((stage, "--no-resume" in cmd))
        if stage == "vdb":
            (doc / "Tree_vdb").mkdir()
        return SimpleNamespace(returncode=0)

    runner.executor = executor
    runner.run(["index"])
    assert calls == [("all", False), ("vdb", True)]
    assert runner.status["full"]["index"]["status"] == "ok"
    assert runner.status["full"]["index:vdb-retry"]["status"] == "ok"


def test_vdb_retry_not_attempted_when_tree_is_missing(tmp_path):
    calls = []
    runner = _live_runner(tmp_path, ["full"], _recording_executor(calls))
    runner.run(["index"])
    assert calls == [("full", "index")]  # nothing to rebuild: no tree/graph on disk
    assert runner.status["full"]["index"]["status"] == "failed"
