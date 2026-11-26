from typing import Any

from Core.configs.polybook_config import PolyBookConfig

LANGUAGE_NAMES = {
    "vi": "Vietnamese",
    "en": "English",
    "zh": "Chinese",
    "ja": "Japanese",
    "ko": "Korean",
}


def polybook_flags(cfg: Any) -> PolyBookConfig:
    """Single access point for PolyBookRAG flags. Defaults to all-on."""
    flags = getattr(cfg, "polybook", None) if cfg is not None else None
    return flags if isinstance(flags, PolyBookConfig) else PolyBookConfig()


def get_language_name(lang_code: str) -> str:
    return LANGUAGE_NAMES.get((lang_code or "").lower(), "the same as the document")


def summary_language(cfg: Any) -> str:
    """Language for tree-node summaries: document language with C2, English without."""
    if not polybook_flags(cfg).c2_language_sync:
        return "English"
    mineru = getattr(cfg, "mineru", None)
    return get_language_name(getattr(mineru, "lang", None) or "vi")
