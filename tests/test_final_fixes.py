import logging
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from Core.configs.polybook_config import PolyBookConfig


# ---- item 1: summary prompt language ----
def test_summary_language_rule_helper():
    from Core.prompts.language_rule import summary_language_rule
    from Core.prompts.summary_prompt import NODE_SUMMARY_PROMPT, SEC_SUMMARY_PROMPT

    for tpl in (NODE_SUMMARY_PROMPT, SEC_SUMMARY_PROMPT):
        formatted = tpl.format(node_text="x", section_text="x", content_summary="x", language="English")
        assert summary_language_rule(formatted, True) == formatted
        out = summary_language_rule(formatted, False)
        assert "same language" not in out
        assert "English" in out


def test_summary_prompt_builders_use_flag():
    from Core.pipelines import tree_node_summary as t
    import inspect

    for fn in (t.get_node_summary_prompt, t.get_sec_summary_prompt):
        assert inspect.signature(fn).parameters["language_sync"].default is True


# ---- item 2: _retrieve guard ----
def _fake(flags, selection=None):
    from Core.rag.gbc_rag import GBCRAG

    calls = []
    fake = SimpleNamespace(
        flags=flags,
        variant="standard",
        gbc_index=SimpleNamespace(TreeIndex=SimpleNamespace(root_node=SimpleNamespace(index_id=0))),
    )
    fake._get_query_entity = lambda q: {}
    fake.link_tree_node = lambda m: [{"index_id": 5}]
    fake.llm_section_selection = lambda q, n, ctx: None  # leaves retrieval_sec_ids == []
    fake.get_GBC_info = lambda ctx: calls.append(list(ctx.retrieval_sec_ids))
    return GBCRAG, fake, calls


def test_retrieve_empty_selection_root_fallback_with_c3():
    from Core.rag.gbc_utils import SubStep
    cls, fake, calls = _fake(PolyBookConfig())
    ctx = SubStep(sub_query="q", sub_number=0)
    cls._retrieve(fake, "q", ctx)
    assert calls == [[0]]


def test_retrieve_empty_selection_no_call_without_c3():
    from Core.rag.gbc_utils import SubStep
    cls, fake, calls = _fake(PolyBookConfig(c3_robust_retrieval=False))
    ctx = SubStep(sub_query="q", sub_number=0)
    cls._retrieve(fake, "q", ctx)
    assert calls == []
    assert ctx.retrieval_sec_ids == []


def _selection_fake(flags):
    from Core.rag.gbc_rag import GBCRAG

    fake = SimpleNamespace(
        flags=flags,
        select_depth=1,
        gbc_index=SimpleNamespace(TreeIndex=SimpleNamespace(
            root_node=SimpleNamespace(index_id=0),
            get_nodes_at_depth=lambda d: [SimpleNamespace(index_id=7)],
        )),
    )
    fake.link_section = lambda nodes: {}
    fake.prep_SecSel_prompt = lambda **kw: "p"
    fake.llm = SimpleNamespace(get_json_completion=lambda *a, **k: None)
    return GBCRAG, fake


def test_llm_section_selection_c3_gate():
    from Core.rag.gbc_utils import SubStep
    cls, fake = _selection_fake(PolyBookConfig(c3_robust_retrieval=False))
    ctx = SubStep(sub_query="q", sub_number=0)
    cls.llm_section_selection(fake, "q", [], ctx)
    assert ctx.retrieval_sec_ids == []
    cls, fake = _selection_fake(PolyBookConfig())
    ctx = SubStep(sub_query="q", sub_number=0)
    cls.llm_section_selection(fake, "q", [], ctx)
    assert ctx.retrieval_sec_ids == [0]


# ---- item 3: strict config ----
def test_polybook_config_forbids_unknown_keys():
    with pytest.raises(ValidationError):
        PolyBookConfig(c1_enrich=False)


def test_load_system_config_rejects_unknown_polybook_key(tmp_path):
    import yaml
    from Core.configs.system_config import load_system_config

    base = yaml.safe_load(open("config/gbc.yaml", encoding="utf-8"))
    base["polybook"] = {"c1_enrich": False}
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(base, allow_unicode=True), encoding="utf-8")
    with pytest.raises(Exception):
        load_system_config(str(p))


def test_gbcrag_warns_when_flags_fall_back(caplog):
    from Core.rag.gbc_rag import warn_if_default_flags

    with caplog.at_level(logging.WARNING, logger="Core.rag.gbc_rag"):
        warn_if_default_flags(SimpleNamespace())
        warn_if_default_flags(SimpleNamespace(config=SimpleNamespace()))
    assert len([r for r in caplog.records if "polybook" in r.getMessage().lower()]) == 2
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="Core.rag.gbc_rag"):
        warn_if_default_flags(SimpleNamespace(config=SimpleNamespace(polybook=PolyBookConfig())))
    assert not caplog.records


# ---- item 5: LLMExtractor prompt ----
def _extract_prompts(language_sync):
    from Core.pipelines.kg_extractor import LLMExtractor

    prompts = []

    class FakeLLM:
        def get_completion(self, p):
            prompts.append(p if isinstance(p, str) else None)
            return "done"

    ex = LLMExtractor(SimpleNamespace(max_gleaning=0, image_description_force=False),
                      FakeLLM(), language_sync=language_sync)
    ex._extract_records_from_text("Đây là văn bản.")
    return prompts[0]


def test_llm_extractor_english_rule_when_sync_off():
    p = _extract_prompts(False)
    assert "English" in p
    assert "same language" not in p and "match the language" not in p


def test_llm_extractor_keeps_rules_when_sync_on():
    p = _extract_prompts(True)
    assert "same language" in p or "match the language" in p
