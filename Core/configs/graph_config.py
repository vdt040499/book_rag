from dataclasses import dataclass, field

from Core.configs.embedding_config import EmbeddingConfig
from Core.configs.rerank_config import RerankerConfig


@dataclass
class GraphConfig:
    # KG extraction
    extractor_type: str = "llm"  # Options: "llm", "local"
    local_model_name: str = "en_core_web_sm"
    image_description_force: bool = False
    max_gleaning: int = 0

    # KG refinement
    refine_type: str = "advanced"  # Options: "basic", "advanced"
    g: float = 0.6 # For advanced refinement, the Gradient-based similar threshold
    # Rebuild controls
    force_rebuild_kg: bool = False
    force_reextract_kg: bool = False
    # Basic denoise controls for entity names
    max_entity_name_words: int = 18
    max_entity_name_chars: int = 120

    embedding_config: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    reranker_config: RerankerConfig = field(default_factory=RerankerConfig)
