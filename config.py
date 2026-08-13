import os
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class Config:
    pdf_dir: Path = Path("data/pdf")
    # RAG_CHROMA_DIR swaps the index for one run (chunking experiments) without
    # editing this file, so the default stays the production index.
    chroma_dir: Path = Path(os.environ.get("RAG_CHROMA_DIR", "chroma_db/chunk_1000_overlap_200"))
    ollama_url: str = "http://localhost:11434"
    llm_model: str = "qwen3.5:2b-mlx"
    judge_model: str = "gemma3:4b"   # RAGAS judge: no thinking mode, so it returns parseable JSON
    embed_model: str = "qwen3-embedding:0.6b"
    collection_name: str = "papers"
    query_instruction: str = (
        "Given a question about machine learning research, "
        "retrieve passages from academic papers that answer it"
    )
    rerank_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    candidate_k: int = 20      # per-leg retrieval pool (BM25 + dense) before reranking
    # The reranker fills a character budget rather than a fixed chunk count, so
    # strategies with different chunk sizes send the generator comparable context.
    rerank_char_budget: int = 4000
    rerank_top_k: int = 20     # ceiling on kept chunks; the budget normally binds first
    rerank_max_length: int = 512   # cross-encoder input window
    rerank_window_overlap: int = 50
    keywords_weight: float = 0.5   # BM25 leg of the ensemble
    semantic_weight: float = 0.5   # dense leg of the ensemble
    max_history_messages: int = 10
    chunk_size: int = 1000
    chunk_overlap: int = 200
    temperature: float = 1.0
    relevance_threshold: float = 0.3
    hnsw_space: str = "cosine"

    @property
    def collection_configuration(self):
        return {"hnsw": {"space": self.hnsw_space}}
