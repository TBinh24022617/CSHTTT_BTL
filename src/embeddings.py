"""
Local CPU Embedding wrapper (Sentence-Transformers) with in-memory singleton cache
so models are loaded only once per process during experiments & Streamlit demo.
"""
from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer


_MODEL_CACHE: dict[str, SentenceTransformer] = {}


def get_embedder(model_name: str) -> SentenceTransformer:
    if model_name not in _MODEL_CACHE:
        _MODEL_CACHE[model_name] = SentenceTransformer(model_name, device="cpu")
    return _MODEL_CACHE[model_name]


def encode_texts(texts: list[str], model_name: str, normalize: bool = True) -> np.ndarray:
    if not texts:
        return np.zeros((0, 384), dtype=np.float32)
    model = get_embedder(model_name)
    vecs = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=normalize,
    )
    return np.asarray(vecs, dtype=np.float32)


def cosine_sim(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    na = float(np.linalg.norm(vec_a))
    nb = float(np.linalg.norm(vec_b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (na * nb))


def mean_question_similarity(
    original_question: str,
    generated_questions: list[str],
    model_name: str,
) -> tuple[float, list[float]]:
    """
    Compute AR = (1/n) * sum_{i=1}^n cos(e(q), e(q_i)) exactly per Eq. (1) of Es et al. (2024).
    """
    valid_qs = [q.strip() for q in generated_questions if q and q.strip()]
    if not valid_qs:
        return 0.0, []
    all_vecs = encode_texts([original_question.strip()] + valid_qs, model_name=model_name, normalize=True)
    q_vec = all_vecs[0]
    sims = [float(np.dot(q_vec, all_vecs[i + 1])) for i in range(len(valid_qs))]
    return float(np.mean(sims)), sims
