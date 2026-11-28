import textwrap
from types import SimpleNamespace

from Core.configs.polybook_config import PolyBookConfig


def _write_yaml(tmp_path, text):
    path = tmp_path / "cfg.yaml"
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return str(path)


def test_defaults_all_on():
    flags = PolyBookConfig()
    assert flags.c1_enrich_context and flags.c2_language_sync and flags.c3_robust_retrieval


def test_load_polybook_block(tmp_path):
    from Core.configs.system_config import load_system_config

    cfg = load_system_config(_write_yaml(tmp_path, """
        mineru:
          backend: pipeline
          method: auto
          lang: vi
        polybook:
          c2_language_sync: false
        rag:
          strategy: gbc
    """))
    assert cfg.polybook.c2_language_sync is False
    assert cfg.polybook.c1_enrich_context is True


def test_legacy_enrich_context_maps_to_c1(tmp_path):
    from Core.configs.system_config import load_system_config

    cfg = load_system_config(_write_yaml(tmp_path, """
        mineru:
          backend: pipeline
          method: auto
          lang: vi
        rag:
          strategy: gbc
          enrich_context: false
    """))
    assert cfg.polybook.c1_enrich_context is False


def test_polybook_block_wins_over_legacy(tmp_path):
    from Core.configs.system_config import load_system_config

    cfg = load_system_config(_write_yaml(tmp_path, """
        mineru:
          backend: pipeline
          method: auto
          lang: vi
        polybook:
          c1_enrich_context: true
        rag:
          strategy: gbc
          enrich_context: false
    """))
    assert cfg.polybook.c1_enrich_context is True


def test_polybook_flags_defaults_when_missing():
    from Core.utils.polybook_flags import polybook_flags

    assert polybook_flags(None) == PolyBookConfig()
    assert polybook_flags(SimpleNamespace()) == PolyBookConfig()


def test_summary_language():
    from Core.utils.polybook_flags import summary_language

    on = SimpleNamespace(polybook=PolyBookConfig(), mineru=SimpleNamespace(lang="vi"))
    off = SimpleNamespace(polybook=PolyBookConfig(c2_language_sync=False), mineru=SimpleNamespace(lang="vi"))
    assert summary_language(on) == "Vietnamese"
    assert summary_language(off) == "English"
    # mineru.lang is an OCR group ("latin"), not an ISO code: it must not change the C2 language
    latin = SimpleNamespace(polybook=PolyBookConfig(), mineru=SimpleNamespace(lang="latin"))
    assert summary_language(latin) == "Vietnamese"
    assert summary_language(SimpleNamespace(polybook=PolyBookConfig(language="en"), mineru=SimpleNamespace(lang="latin"))) == "English"


def test_resolve_enrich_context_reads_polybook():
    from Core.pipelines.vdb_index import _resolve_enrich_context

    on = SimpleNamespace(cfg=SimpleNamespace(polybook=PolyBookConfig()))
    off = SimpleNamespace(cfg=SimpleNamespace(polybook=PolyBookConfig(c1_enrich_context=False)))
    assert _resolve_enrich_context(on) is True
    assert _resolve_enrich_context(off) is False
    assert _resolve_enrich_context(SimpleNamespace(cfg=None)) is True


def test_strip_answer_language_rule_on_real_prompts():
    from Core.prompts.gbc_prompt import ITER_GENERATION_SYS_PROMPT, SYNTHESIS_SYS_PROMPT
    from Core.prompts.language_rule import strip_answer_language_rule

    for prompt in (ITER_GENERATION_SYS_PROMPT, SYNTHESIS_SYS_PROMPT):
        assert "same language" in prompt.lower()
        stripped = strip_answer_language_rule(prompt)
        assert "same language" not in stripped.lower()
        assert "vietnamese" not in stripped.lower()
        assert stripped.strip()


def test_answer_language_instruction():
    from Core.prompts.language_rule import answer_language_instruction

    assert "Vietnamese" in answer_language_instruction(True)
    assert answer_language_instruction(False) == ""


def test_answer_agent_language_sync_flag():
    from Core.rag.gbc_answer import AnswerAgent

    on = AnswerAgent(llm=None, vlm=None)
    off = AnswerAgent(llm=None, vlm=None, language_sync=False)
    assert "Vietnamese" in on._language_instruction("Câu hỏi?")
    assert off._language_instruction("Câu hỏi?") == ""
    assert "same language" in on.iter_sys_prompt.lower()
    assert "same language" not in off.iter_sys_prompt.lower()
    assert "same language" not in off.synthesis_sys_prompt.lower()


def test_tree_node_summary_uses_shared_language_helpers():
    import Core.pipelines.tree_node_summary as tns
    from Core.utils import polybook_flags as pf

    assert tns.get_language_name is pf.get_language_name
    assert tns.summary_language is pf.summary_language


KG_TEMPLATE_NAMES = [
    "ENTITY_EXTRACTION",
    "TABLE_ENTITY_EXTRACTION",
    "TABLE_DESCRIPTION_EXTRACTION",
    "TABLE_BODY_EXTRACTION",
    "IMAGE_ENTITY_EXTRACTION",
    "EQUATION_ENTITY_EXTRACTION",
    "SECTION_ENTITY_EXTRACTION",
]


def test_kg_language_rule_forces_english_without_touching_placeholders():
    import re
    import Core.prompts.kg_prompt as kp
    from Core.prompts.language_rule import kg_language_rule

    for name in KG_TEMPLATE_NAMES:
        template = getattr(kp, name)
        assert kg_language_rule(template, True) == template
        english = kg_language_rule(template, False)
        assert not re.search(r"same language|match the language", english, re.IGNORECASE), name
        assert english.count("{") == template.count("{"), name


def _make_kg_extractor(flags):
    from Core.pipelines.kg_extractor import KGExtractor

    ext = KGExtractor.__new__(KGExtractor)
    ext.flags = flags
    ext.cfg_graph = SimpleNamespace(max_entity_name_words=4, max_entity_name_chars=120)
    return ext


def _kg_res():
    from Core.Index.Graph import Entity, Relationship

    return {
        "entities": [
            Entity(entity_name="Chốt sale", entity_type="concept", description="x"),
            Entity(entity_name="một tên thực thể rất dài quá mức cho phép", entity_type="concept", description="y"),
            Entity(entity_name="Khách hàng", entity_type="person", description="z"),
        ],
        "relations": [
            Relationship(src_entity_name="Chốt sale", tgt_entity_name="Khách hàng",
                         relation_name="Tác Động Đến!!", description="d"),
        ],
    }


def test_res_repair_noise_filter_and_relation_normalization_follow_c3():
    on = _make_kg_extractor(PolyBookConfig()).res_repair(_kg_res())
    off = _make_kg_extractor(PolyBookConfig(c3_robust_retrieval=False)).res_repair(_kg_res())

    on_names = {e.entity_name for e in on["entities"]}
    off_names = {e.entity_name for e in off["entities"]}
    assert "một tên thực thể rất dài quá mức cho phép" not in on_names
    assert "một tên thực thể rất dài quá mức cho phép" in off_names
    assert on["relations"][0].relation_name == "tác_động_đến"
    assert off["relations"][0].relation_name == "Tác Động Đến!!"


def test_kg_extractor_default_flags_and_llm_extractor_language():
    from Core.pipelines.kg_extractor import LLMExtractor

    graph_cfg = SimpleNamespace(max_gleaning=0, image_description_force=False)
    assert LLMExtractor(graph_config=graph_cfg, llm=None).language_sync is True
    assert LLMExtractor(graph_config=graph_cfg, llm=None, language_sync=False).language_sync is False


class _FakeVDB:
    def __init__(self, by_query):
        self.by_query = by_query

    def search(self, query_text, top_k):
        return self.by_query.get(query_text, [])


def _fake_gbcrag(flags, vdb, llm_entities=None):
    from Core.rag.gbc_rag import GBCRAG

    graph = SimpleNamespace(
        get_node_name_from_str=lambda name, typ: f"{name}|{typ}",
        get_node_name_from_entity=lambda e: f"{e.entity_name}|{e.entity_type}",
    )
    fake = SimpleNamespace(
        flags=flags,
        threshold_e=0.3,
        gbc_index=SimpleNamespace(entity_vdb=vdb, GraphIndex=graph),
        llm=SimpleNamespace(
            get_json_completion=lambda prompt, schema: SimpleNamespace(entities=llm_entities or [])
        ),
    )
    fake._entity_map = lambda ents, force_one=False: GBCRAG._entity_map(fake, ents, force_one)
    return fake


def test_entity_map_raw_name_retry_only_with_c3():
    from Core.rag.gbc_rag import GBCRAG

    hit = [{"metadata": {"entity_name": "chốt sale", "entity_type": "CONCEPT"}, "distance": 0.1}]
    ent = SimpleNamespace(entity_name="Chốt Sale", entity_type="concept")
    on = _fake_gbcrag(PolyBookConfig(), _FakeVDB({"chốt sale": hit}))
    off = _fake_gbcrag(PolyBookConfig(c3_robust_retrieval=False), _FakeVDB({"chốt sale": hit}))
    assert dict(GBCRAG._entity_map(on, [ent])) == {"Name: chốt sale\\nType: CONCEPT": ["chốt sale|CONCEPT"]}
    assert dict(GBCRAG._entity_map(off, [ent])) == {}


def test_query_entity_top3_fallback_only_with_c3():
    from Core.Index.Graph import Entity
    from Core.rag.gbc_rag import GBCRAG

    query = "Doanh số tăng bao nhiêu?"
    retrieved = [
        {"metadata": {"entity_name": f"e{i}", "entity_type": "CONCEPT"}, "distance": 0.5}
        for i in range(5)
    ]
    llm_ents = [Entity(entity_name="không khớp", entity_type="concept")]
    on = _fake_gbcrag(PolyBookConfig(), _FakeVDB({query: retrieved}), llm_ents)
    off = _fake_gbcrag(PolyBookConfig(c3_robust_retrieval=False), _FakeVDB({query: retrieved}),
                       [Entity(entity_name="không khớp", entity_type="concept")])
    assert len(GBCRAG._get_query_entity(on, query)) == 3
    assert len(GBCRAG._get_query_entity(off, query)) == 0


def test_retrieve_root_fallback_only_with_c3():
    from Core.rag.gbc_rag import GBCRAG
    from Core.rag.gbc_utils import SubStep

    calls = []

    def build(flags):
        fake = SimpleNamespace(
            flags=flags,
            variant="standard",
            gbc_index=SimpleNamespace(TreeIndex=SimpleNamespace(root_node=SimpleNamespace(index_id=0))),
        )
        fake._get_query_entity = lambda q: {}
        fake.link_tree_node = lambda m: []
        fake.get_GBC_info = lambda ctx: calls.append(list(ctx.retrieval_sec_ids))
        return fake

    ctx_on = SubStep(sub_query="q", sub_number=0)
    GBCRAG._retrieve(build(PolyBookConfig()), "q", ctx_on)
    assert calls == [[0]]

    calls.clear()
    ctx_off = SubStep(sub_query="q", sub_number=0)
    GBCRAG._retrieve(build(PolyBookConfig(c3_robust_retrieval=False)), "q", ctx_off)
    assert calls == []
    assert ctx_off.retrieval_sec_ids == []


def test_res_repair_c3_blocks_noisy_names_reintroduced_by_relations():
    from Core.Index.Graph import Entity, Relationship

    noisy = "một tên thực thể rất dài quá mức cho phép"

    def res():
        return {
            "node_idx": 0,
            "entities": [
                Entity(entity_name="Chốt sale", entity_type="concept", description="x"),
                Entity(entity_name="Khách hàng", entity_type="person", description="z"),
            ],
            "relations": [
                Relationship(src_entity_name="Chốt sale", tgt_entity_name=noisy,
                             relation_name="liên quan", description="d"),
                Relationship(src_entity_name="Chốt sale", tgt_entity_name="Khách hàng",
                             relation_name="tác động", description="d"),
            ],
        }

    on = _make_kg_extractor(PolyBookConfig()).res_repair(res())
    off = _make_kg_extractor(PolyBookConfig(c3_robust_retrieval=False)).res_repair(res())
    # C3 on: the noisy endpoint is not re-created as an UNKNOWN entity and its relation is dropped
    assert noisy not in {e.entity_name for e in on["entities"]}
    assert [r.tgt_entity_name for r in on["relations"]] == ["khách hàng"]  # names are lower-cased by res_repair
    # C3 off (baseline): original behaviour, the entity is created and the relation kept
    assert noisy in {e.entity_name for e in off["entities"]}
    assert len(off["relations"]) == 2
