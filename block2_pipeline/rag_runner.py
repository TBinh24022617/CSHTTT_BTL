"""
Khối 3 của Pipeline mở rộng (Multi-Config RAG Runner):
Cài đặt và đối sánh trực tiếp các cấu hình RAG đối lập trên cùng kho tài liệu và câu hỏi:
- `A_baseline`: Dense Vector Search thuần, chunk_size=1200, overlap=150, top_k=5, rerank=False.
- `B_improved`: Hybrid Search (BM25 + Dense hợp nhất bằng Reciprocal Rank Fusion RRF k=60)
  kèm tầng Fine-grained Sentence & Keyword Reranking, chunk_size=500, overlap=100, top_k=3.

Ghi nhận đầy đủ các chỉ số vận hành HTTT: độ dài ngữ cảnh (ký tự & ước lượng token),
số token thực tế tiêu thụ và độ trễ phản hồi từng giai đoạn (giây).
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from block2_pipeline.ingest import TextChunk, chunk_document, split_into_sentences
from src.config import BLOCK2_PRIMARY_EMBED, GENERATOR_MODEL
from src.embeddings import encode_texts
from src.llm_client import GroqLLMClient


@dataclass
class RAGConfig:
    name: str
    retrieval_mode: str  # "dense" | "hybrid_rrf"
    chunk_size: int
    overlap: int
    top_k: int
    use_rerank: bool = False
    rrf_k: int = 60
    candidate_pool: int = 12


CONFIG_A_BASELINE = RAGConfig(
    name="A_baseline",
    retrieval_mode="dense",
    chunk_size=1200,
    overlap=150,
    top_k=5,
    use_rerank=False,
)

CONFIG_B_IMPROVED = RAGConfig(
    name="B_improved",
    retrieval_mode="hybrid_rrf",
    chunk_size=500,
    overlap=100,
    top_k=3,
    use_rerank=True,
    rrf_k=60,
    candidate_pool=12,
)


_VI_STOPWORDS = {
    "là", "và", "của", "các", "có", "được", "trong", "cho", "với", "theo", "tại",
    "những", "này", "khi", "đến", "từ", "về", "hoặc", "như", "thế", "nào", "gì",
    "bao", "nhiêu", "hay", "không", "phải", "thì", "một", "để",
}


def tokenize_vi(text: str) -> list[str]:
    cleaned = re.sub(r"[^\w\sàáảãạăắằẳẵặâấầẩẫậđèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵ]", " ", text.lower())
    tokens = [t for t in cleaned.split() if len(t) > 1 and t not in _VI_STOPWORDS]
    return tokens


class RAGIndex:
    """Chỉ mục truy xuất kép (Dense Vector + BM25 Lexical) chạy cục bộ trên CPU."""

    def __init__(self, doc_data: dict[str, Any], cfg: RAGConfig, embed_model: str = BLOCK2_PRIMARY_EMBED):
        self.cfg = cfg
        self.embed_model = embed_model
        self.chunks: list[TextChunk] = chunk_document(
            doc_data, chunk_size=cfg.chunk_size, overlap=cfg.overlap
        )
        self.chunk_texts = [c.text for c in self.chunks]
        self.dense_matrix = encode_texts(self.chunk_texts, model_name=embed_model, normalize=True)
        tokenized_corpus = [tokenize_vi(t) for t in self.chunk_texts]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def retrieve(self, query: str) -> tuple[list[TextChunk], list[float], float]:
        t0 = time.perf_counter()
        q_vec = encode_texts([query], model_name=self.embed_model, normalize=True)[0]
        dense_scores = np.dot(self.dense_matrix, q_vec)

        if self.cfg.retrieval_mode == "dense":
            top_idx = np.argsort(-dense_scores)[: self.cfg.top_k]
            selected = [self.chunks[int(i)] for i in top_idx]
            scores = [float(dense_scores[int(i)]) for i in top_idx]
            return selected, scores, time.perf_counter() - t0

        # Hybrid Search: BM25 + Dense hợp nhất bằng Reciprocal Rank Fusion (RRF)
        q_tokens = tokenize_vi(query)
        bm25_scores = np.asarray(self.bm25.get_scores(q_tokens), dtype=np.float32)

        dense_ranks = np.argsort(np.argsort(-dense_scores)) + 1
        bm25_ranks = np.argsort(np.argsort(-bm25_scores)) + 1
        rrf_scores = (1.0 / (self.cfg.rrf_k + dense_ranks)) + (1.0 / (self.cfg.rrf_k + bm25_ranks))

        pool_k = min(len(self.chunks), max(self.cfg.top_k, self.cfg.candidate_pool))
        cand_idx = np.argsort(-rrf_scores)[:pool_k]

        if not self.cfg.use_rerank:
            chosen = cand_idx[: self.cfg.top_k]
            return (
                [self.chunks[int(i)] for i in chosen],
                [float(rrf_scores[int(i)]) for i in chosen],
                time.perf_counter() - t0,
            )

        # Reranking mức câu (Max-Sentence Semantic Alignment + Lexical Key-Term Overlap)
        q_tok_set = set(q_tokens)
        reranked: list[tuple[float, int]] = []
        for idx in cand_idx:
            c_txt = self.chunks[int(idx)].text
            sents = [s for s in split_into_sentences(c_txt) if len(s) > 12]
            if sents:
                s_vecs = encode_texts(sents, model_name=self.embed_model, normalize=True)
                max_sent_sim = float(np.max(np.dot(s_vecs, q_vec)))
            else:
                max_sent_sim = float(dense_scores[int(idx)])

            c_toks = set(tokenize_vi(c_txt))
            lex_cov = len(q_tok_set & c_toks) / max(1, len(q_tok_set))
            # Kết hợp hài hòa điểm RRF chuẩn hóa, tương đồng mức câu cao nhất và độ phủ từ khóa nghiệp vụ
            combined = 0.45 * max_sent_sim + 0.35 * lex_cov + 0.20 * float(dense_scores[int(idx)]) + 2.0 * float(rrf_scores[int(idx)])
            reranked.append((combined, int(idx)))

        reranked.sort(key=lambda x: x[0], reverse=True)
        final = reranked[: self.cfg.top_k]
        return (
            [self.chunks[idx] for _, idx in final],
            [float(sc) for sc, _ in final],
            time.perf_counter() - t0,
        )


def generate_rag_answer(
    llm: GroqLLMClient,
    question: str,
    retrieved_chunks: list[TextChunk],
    generator_model: str = GENERATOR_MODEL,
) -> dict[str, Any]:
    context_str = "\n\n".join(c.text for c in retrieved_chunks)
    system_prompt = (
        "Bạn là trợ lý tra cứu văn bản quy chế đào tạo đại học chính xác, trung thực của tổ chức. "
        "CHỈ sử dụng thông tin có trong phần Ngữ cảnh được cung cấp để trả lời câu hỏi bằng tiếng Việt rõ ràng, "
        "đầy đủ các ý liên quan và đi thẳng vào câu hỏi (không mở đầu rườm rà). "
        "Nếu Ngữ cảnh hoàn toàn không chứa thông tin để trả lời câu hỏi, hãy từ chối rõ ràng bằng câu: "
        "'Văn bản quy chế được cung cấp không có thông tin quy định về nội dung này.' "
        "Tuyệt đối không tự suy diễn hoặc bịa thêm con số, mức tiền hay quy định ngoài Ngữ cảnh."
    )
    user_prompt = (
        f"Câu hỏi: {question}\n\n"
        f"Ngữ cảnh trích xuất:\n{context_str}\n\n"
        "Câu trả lời:"
    )
    resp = llm.generate(
        model=generator_model,
        prompt=user_prompt,
        system_prompt=system_prompt,
        temperature=0.1,
        max_tokens=550,
        json_mode=False,
    )
    return {
        "answer": resp.text,
        "context_text": context_str,
        "context_char_len": len(context_str),
        "est_context_tokens": int(round(len(context_str) / 3.5)),
        "prompt_tokens": resp.prompt_tokens,
        "completion_tokens": resp.completion_tokens,
        "total_tokens": resp.total_tokens,
        "generation_latency_sec": resp.latency_sec,
        "retrieved_article_refs": [c.article_ref for c in retrieved_chunks],
        "retrieved_pages": [c.page_num for c in retrieved_chunks],
    }
