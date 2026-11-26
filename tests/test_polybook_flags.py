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


def test_resolve_enrich_context_reads_polybook():
    from Core.pipelines.vdb_index import _resolve_enrich_context

    on = SimpleNamespace(cfg=SimpleNamespace(polybook=PolyBookConfig()))
    off = SimpleNamespace(cfg=SimpleNamespace(polybook=PolyBookConfig(c1_enrich_context=False)))
    assert _resolve_enrich_context(on) is True
    assert _resolve_enrich_context(off) is False
    assert _resolve_enrich_context(SimpleNamespace(cfg=None)) is True
