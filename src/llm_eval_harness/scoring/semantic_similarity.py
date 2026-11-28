from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim

from llm_eval_harness.config.settings import settings

_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        try:
            _model = SentenceTransformer(settings.embedding_model, local_files_only=True)
        except Exception:
            _model = SentenceTransformer(settings.embedding_model)
    return _model


def compute_similarity(text_a: str, text_b: str) -> float:
    model = _get_model()
    embeddings = model.encode([text_a, text_b])
    score = cos_sim(embeddings[0], embeddings[1]).item()
    return round(float(score), 4)
