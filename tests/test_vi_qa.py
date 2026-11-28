import random
from pathlib import Path
from types import SimpleNamespace

import pytest

from Core.Index.Tree import NodeType

LONG = "Nội dung dài về kỹ thuật bán hàng. " * 10


class _N:
    def __init__(self, idx, ntype, content="", page=0, parent=None, caption=None, table_body=None):
        self.index_id = idx
        self.type = ntype
        self.meta_info = SimpleNamespace(content=content, page_idx=page, caption=caption,
                                         table_body=table_body, footnote=None)
        self.children = []
        self.parent = parent
        self.summary = ""
        if parent is not None:
            parent.children.append(self)


class _Tree:
    def __init__(self, nodes):
        self.nodes = nodes
        self.root_node = nodes[0]

    def get_nodes(self, hasRoot=False):
        return self.nodes if hasRoot else self.nodes[1:]

    def get_path_from_root(self, node_id):
        node, path = self.nodes[node_id], []
        while node.parent is not None:
            path.append(node)
            node = node.parent
        return list(reversed(path))


def _book():
    root = _N(0, "root")
    c1 = _N(1, NodeType.TITLE, "Chương 1", 0, root)
    nodes = [root, c1]
    nodes.append(_N(2, NodeType.TEXT, LONG, 1, c1))
    nodes.append(_N(3, NodeType.TEXT, LONG, 2, c1))
    nodes.append(_N(4, NodeType.TABLE, "", 2, c1, caption="Bảng doanh số", table_body="<table>" + "x" * 80 + "</table>"))
    c2 = _N(5, NodeType.TITLE, "Chương 2", 4, root)
    nodes.append(c2)
    nodes.append(_N(6, NodeType.TEXT, LONG, 5, c2))
    nodes.append(_N(7, NodeType.TEXT, LONG, 6, c2))
    nodes.append(_N(8, NodeType.TEXT, "ngắn", 6, c2))
    return _Tree(nodes)


def test_flatten_tree():
    from Scripts.vi_eval.qa_common import flatten_tree

    nodes = {n["node_id"]: n for n in flatten_tree(_book())}
    assert nodes[2]["section_path"] == ["Chương 1"]
    assert nodes[2]["section_id"] == 1 and nodes[2]["page"] == 2
    assert nodes[4]["type"] == "table" and "Bảng doanh số" in nodes[4]["text"]
    assert nodes[1]["is_title"] and nodes[1]["children"] == [2, 3, 4]


def test_samplers():
    from Scripts.vi_eval.qa_common import flatten_tree, sample_global, sample_multi, sample_single

    nodes, rng = flatten_tree(_book()), random.Random(0)
    singles = sample_single(nodes, 10, rng)
    assert {n["node_id"] for n in singles} == {2, 3, 4, 6, 7}
    for a, b in sample_multi(nodes, 3, rng):
        assert a["section_id"] != b["section_id"]
    groups = sample_global(nodes, 5, rng)
    # Chương 2 chỉ có 2 nút lá đủ dài (node 8 quá ngắn) nên không đạt min_leaves=3.
    assert {g["section"]["node_id"] for g in groups} == {1}


def test_tree_stats():
    from Scripts.vi_eval.qa_common import flatten_tree, tree_stats

    stats = tree_stats(flatten_tree(_book()))
    assert stats == {"pages": 7, "sections": 2, "tables": 1, "images": 0,
                     "text_nodes": 5, "empty_text_ratio": 0.2}


def test_make_record():
    from Scripts.vi_eval.generate_qa import make_record
    from Scripts.vi_eval.qa_common import flatten_tree

    nodes = {n["node_id"]: n for n in flatten_tree(_book())}
    rec = make_record("book", "data/sach/book.pdf", "global",
                      {"question": "Chương 1 liệt kê gì?", "answer": ["A", "B"], "answer_format": "List"},
                      [nodes[2], nodes[4]])
    assert rec["answer"] == "['A', 'B']" and rec["evidence_pages"] == "[2, 3]"
    assert rec["evidence_sources"] == "['Pure-text', 'Table']" and rec["verified"] is False
    na = make_record("book", "p.pdf", "unanswerable", {"question": "Tác giả sinh năm nào?"}, [])
    assert na["answer"] == "Not answerable" and na["answer_format"] == "None" and na["evidence_pages"] == "[]"
    assert make_record("book", "p.pdf", "single", {"skip": True}, [nodes[2]]) is None
    assert make_record("book", "p.pdf", "single", {"question": "q", "answer": "x", "answer_format": "Bad"}, [nodes[2]]) is None


def test_generate_for_doc_survives_failures():
    from Scripts.vi_eval.generate_qa import generate_for_doc

    calls = {"n": 0}

    def ask(prompt):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("quota")
        return {"question": "Câu hỏi?", "answer": "12", "answer_format": "Int"}

    recs = generate_for_doc(_book(), "book", "data/sach/book.pdf", ask, random.Random(0))
    assert recs and all(r["doc_uuid"] == "book" for r in recs)
    assert {r["question_type"] for r in recs} == {"single", "multi", "global", "unanswerable"}


def _many_titles_book(n):
    root = _N(0, "root")
    nodes = [root]
    for i in range(n):
        t = _N(len(nodes), NodeType.TITLE, f"Chương {i + 1}", i, root)
        nodes.append(t)
        nodes.append(_N(len(nodes), NodeType.TEXT, LONG, i, t))
    return _Tree(nodes)


def test_unanswerable_prompts_are_diverse():
    from Scripts.vi_eval.generate_qa import generate_for_doc

    prompts = []

    def ask(prompt):
        prompts.append(prompt)
        return {"question": "Câu hỏi?", "skip": True}

    generate_for_doc(_many_titles_book(6), "book", "data/sach/book.pdf", ask, random.Random(0))
    un = [p for p in prompts if "Mục lục" in p]
    assert len(un) == 4
    assert len(set(un)) == 4

    prompts.clear()
    generate_for_doc(_Tree([_N(0, "root")]), "book", "data/sach/book.pdf", ask, random.Random(0))
    assert len([p for p in prompts if "Mục lục" in p]) == 4


def _draft(qtype="single", **kw):
    base = {"question": "q?", "answer": "12", "answer_format": "Int", "question_type": qtype,
            "evidence_pages": "[3]", "evidence_sources": "['Pure-text']", "doc_uuid": "book",
            "doc_path": "/abs/repo/data/sach/book.pdf", "source_node_ids": [2],
            "verified": True, "reviewer_note": ""}
    base.update(kw)
    return base


def test_finalize_filters_and_relativizes():
    from Scripts.vi_eval.finalize_qa import finalize

    drafts = [_draft(), _draft(verified=False)]
    records, warnings = finalize(drafts, repo_root=Path("/abs/repo"))
    assert len(records) == 1
    assert records[0]["doc_path"] == "data/sach/book.pdf"
    assert "verified" not in records[0] and "reviewer_note" not in records[0]
    assert any("book" in w and "multi" in w for w in warnings)


def test_finalize_rejects_invalid_verified():
    from Scripts.vi_eval.finalize_qa import finalize

    with pytest.raises(ValueError, match="unanswerable"):
        finalize([_draft("unanswerable")], repo_root=Path("/abs/repo"))


def test_resolve_provider():
    from Scripts.vi_eval.generate_qa import resolve_provider

    url, env, model = resolve_provider("groq")
    assert (env, model) == ("GROQ_API_KEY", "openai/gpt-oss-20b") and "groq.com" in url
    url, env, model = resolve_provider("gemini")
    assert (env, model) == ("GEMINI_API_KEY", "gemini-2.5-flash") and "generativelanguage" in url
    assert resolve_provider("groq", "other-model")[2] == "other-model"
    import pytest

    with pytest.raises(ValueError):
        resolve_provider("openai")


def test_finalize_main_refuses_zero_verified(tmp_path, monkeypatch):
    import json
    import pytest
    from Scripts.vi_eval import finalize_qa

    drafts = tmp_path / "drafts"
    drafts.mkdir()
    (drafts / "a.json").write_text(json.dumps([{"question": "q", "verified": False}]), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["finalize_qa", "--drafts", str(drafts),
                                     "--out-json", str(tmp_path / "o.json"), "--out-yaml", str(tmp_path / "o.yaml")])
    with pytest.raises(SystemExit) as exc:
        finalize_qa.main()
    assert "0 verified" in str(exc.value)
    assert not (tmp_path / "o.json").exists()
