from pydantic import BaseModel, ConfigDict, Field


class PolyBookConfig(BaseModel):
    """Feature flags for PolyBookRAG improvements.

    See docs/superpowers/specs/2026-11-26-vi-eval-ablation-design.md §4.
    All flags on = PolyBookRAG; all off = BookRAG baseline (C4 stays on).
    """

    model_config = ConfigDict(extra="forbid")

    c1_enrich_context: bool = Field(
        default=True, description="C1: breadcrumbs + parent summary before embed/rerank."
    )
    c2_language_sync: bool = Field(
        default=True,
        description="C2: summaries, KG descriptions and answers follow the document/question language.",
    )
    c3_robust_retrieval: bool = Field(
        default=True, description="C3: retrieval fallbacks and KG noise filtering."
    )
