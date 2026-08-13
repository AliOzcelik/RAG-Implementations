from langchain_community.retrievers import BM25Retriever
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_classic.retrievers import EnsembleRetriever, ContextualCompressionRetriever
from langchain_core.documents import Document

from vectorstore import get_vector_store, get_embeddings
from config import Config

cfg = Config()

class EmptyCorpusError(RuntimeError):
    """The target Chroma collection holds no documents — nothing to retrieve from."""


def load_corpus(batch_size=5000):
    embedding_model = get_embeddings(cfg.embed_model, cfg.ollama_url)
    vector_store = get_vector_store(str(cfg.chroma_dir), cfg.collection_name, embedding_model)

    # Page through the collection: an unbounded get() binds one SQL variable per
    # row and blows past SQLite's limit on large corpora ("too many SQL variables").
    documents = []
    offset = 0
    while True:
        batch = vector_store.get(limit=batch_size, offset=offset)
        contents = batch["documents"]
        if not contents:
            break
        documents.extend(
            Document(page_content=content, metadata=meta or {})
            for content, meta in zip(contents, batch["metadatas"])
        )
        offset += len(contents)

    if not documents:
        raise EmptyCorpusError(
            f"No documents in collection '{cfg.collection_name}' at {cfg.chroma_dir}. "
            "Run POST /ingest to populate it."
        )

    return documents, vector_store


def get_bm25_vectorstore():
    documents, vector_store = load_corpus()
    bm25_retriever = BM25Retriever.from_documents(documents, k=cfg.candidate_k)
    return bm25_retriever, vector_store


def get_ensemble_retriever(keywords_weight=cfg.keywords_weight,
                           semantic_weight=cfg.semantic_weight):
    bm25_retriever, vector_store = get_bm25_vectorstore()
    semantic_retriever = vector_store.as_retriever(search_kwargs={"k": cfg.candidate_k})

    hybrid_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, semantic_retriever],
        weights=[keywords_weight, semantic_weight],
    )
    return hybrid_retriever


class ScoringReranker(CrossEncoderReranker):
    max_length: int = cfg.rerank_max_length
    window_overlap: int = cfg.rerank_window_overlap
    char_budget: int = cfg.rerank_char_budget

    def windows(self, text, budget):
        tokenizer = self.model.client.tokenizer
        token_ids = tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"]
        if len(token_ids) <= budget:
            return [text]
        step = max(budget - self.window_overlap, 1)
        return [tokenizer.decode(token_ids[i:i + budget])
                for i in range(0, len(token_ids), step)]

    def compress_documents(self, documents, query, callbacks=None):
        if not documents:
            return []

        tokenizer = self.model.client.tokenizer
        # Leave room for the query and the model's special tokens.
        query_length = len(tokenizer(query, add_special_tokens=False, verbose=False)["input_ids"])
        budget = max(self.max_length - query_length - 4, 1)

        pairs, owners = [], []
        for i, doc in enumerate(documents):
            for window in self.windows(doc.page_content, budget):
                pairs.append((query, window))
                owners.append(i)

        # A chunk longer than the window takes its best window's score, so the
        # tail still counts instead of being silently truncated away.
        scores = [float("-inf")] * len(documents)
        for i, score in zip(owners, self.model.score(pairs)):
            scores[i] = max(scores[i], score)

        ranked = sorted(zip(documents, scores), key=lambda x: x[1], reverse=True)
        kept, used = [], 0
        for doc, score in ranked[: self.top_n]:
            # Stop on the character budget, not a chunk count: a fixed k would hand
            # the generator 2k characters of small chunks or 8k of large ones.
            # Stop where the total is closest to the budget, so large chunks don't
            # systematically undershoot by quitting before they would cross it.
            if kept and abs(used + len(doc.page_content) - self.char_budget) > abs(used - self.char_budget):
                break
            # BM25Retriever hands back its own cached corpus objects, so score
            # a copy — writing in place would leave stale scores behind.
            doc = doc.model_copy(deep=True)
            doc.metadata["relevance_score"] = float(score)
            kept.append(doc)
            used += len(doc.page_content)
        return kept


def get_reranker():
    model = HuggingFaceCrossEncoder(model_name=cfg.rerank_model,
                                    model_kwargs={"max_length": cfg.rerank_max_length})
    reranker = ScoringReranker(model=model, top_n=cfg.rerank_top_k)
    return reranker


def get_hybrid_retriever(keywords_weight=cfg.keywords_weight,
                         semantic_weight=cfg.semantic_weight):
    ensemble = get_ensemble_retriever(keywords_weight=keywords_weight,
                                      semantic_weight=semantic_weight)
    reranker = get_reranker()

    hybrid_retriever = ContextualCompressionRetriever(
        base_retriever = ensemble,
        base_compressor = reranker,
    )
    return hybrid_retriever
