from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import pypdf
from langchain_chroma import Chroma
from langchain_classic.retrievers import ContextualCompressionRetriever, EnsembleRetriever
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import Config
from rag_chain import build_prompt, get_chat_llm
from ragas_evaluate import load_rows, write_csv
from retriever import ScoringReranker
from router import decide_route
from vectorstore import get_embeddings, get_vector_store


cfg = Config()


@dataclass
class Experiment:
    name: str
    splitter: str  # recursive | token | page | semantic
    chunk_size: int | None = None
    chunk_overlap: int | None = None

    @property
    def collection_name(self) -> str:
        return f"papers_{self.name}"


EXPERIMENTS = [
    Experiment("recursive_500_100", "recursive", 500, 100),
    # recursive_1000_200 is the baseline shape — already scored via
    # eval/ragas_evaluate.py against the existing 'papers' collection
    Experiment("recursive_1500_300", "recursive", 1500, 300),
    Experiment("token_512_64", "token", 512, 64),
    Experiment("page", "page"),
    Experiment("semantic", "semantic"),
]


_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")


def sanitize_text(text: str) -> str:
    """Drop unpaired UTF-16 surrogates (common in math-heavy PDFs)
    so httpx/Ollama can encode the text as valid UTF-8."""
    return _SURROGATE_RE.sub("", text)


def load_pdf_pages(folder: Path) -> list[Document]:
    docs: list[Document] = []
    for pdf_path in sorted(folder.glob("*.pdf")):
        try:
            reader = pypdf.PdfReader(str(pdf_path))
        except Exception as e:
            print(f"  skipping {pdf_path.name}: {e}")
            continue
        for i, page in enumerate(reader.pages):
            try:
                text = page.extract_text()
            except Exception as e:
                print(f"  {pdf_path.name} page {i + 1}: extract failed ({type(e).__name__}), skipping page")
                continue
            if text:
                docs.append(Document(
                    page_content=sanitize_text(text),
                    metadata={"source": pdf_path.name, "page_number": i + 1},
                ))
    return docs


def make_splitter(exp: Experiment):
    if exp.splitter == "recursive":
        return RecursiveCharacterTextSplitter(
            chunk_size=exp.chunk_size, chunk_overlap=exp.chunk_overlap,
        )
    if exp.splitter == "token":
        return RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            chunk_size=exp.chunk_size, chunk_overlap=exp.chunk_overlap,
        )
    if exp.splitter == "page":
        return None  # keep one Document per page
    if exp.splitter == "semantic":
        try:
            from langchain_experimental.text_splitter import SemanticChunker
            from langchain_ollama import OllamaEmbeddings
        except ImportError as e:
            raise SystemExit(
                "Semantic chunking needs langchain_experimental. Install:\n"
                "  venv/bin/pip install langchain-experimental\n"
            ) from e
        return SemanticChunker(OllamaEmbeddings(model=cfg.embed_model, base_url=cfg.ollama_url))
    raise ValueError(f"unknown splitter: {exp.splitter}")


def collection_has_docs(collection_name: str) -> bool:
    embeddings = get_embeddings(cfg.embed_model, cfg.ollama_url)
    vs = get_vector_store(str(cfg.chroma_dir), collection_name, embeddings)
    try:
        return vs._collection.count() > 0
    except Exception:
        return False


INGEST_BATCH = 64


def ingest(exp: Experiment, docs: list[Document]) -> int:
    splitter = make_splitter(exp)
    chunks = docs if splitter is None else splitter.split_documents(docs)
    embeddings = get_embeddings(cfg.embed_model, cfg.ollama_url)
    vs = Chroma(
        persist_directory=str(cfg.chroma_dir),
        collection_name=exp.collection_name,
        embedding_function=embeddings,
        collection_configuration=cfg.collection_configuration,
    )
    total = len(chunks)
    print(f"  Embedding {total} chunks in batches of {INGEST_BATCH}")
    failed_batches = 0
    for i in range(0, total, INGEST_BATCH):
        batch = chunks[i:i + INGEST_BATCH]
        try:
            vs.add_documents(batch)
        except Exception as e:
            failed_batches += 1
            print(f"    batch @ {i}: {type(e).__name__}: {str(e)[:120]} — skipping {len(batch)} chunks")
            continue
        done = min(i + INGEST_BATCH, total)
        if done % (INGEST_BATCH * 10) == 0 or done == total:
            print(f"    {done}/{total}")
    if failed_batches:
        print(f"  Done with {failed_batches} failed batch(es)")
    return total


FETCH_PAGE = 5000


def fetch_all_documents(vector_store) -> list[Document]:
    """Page through Chroma to avoid SQLite variable-count limits on large collections."""
    documents: list[Document] = []
    offset = 0
    while True:
        page = vector_store.get(limit=FETCH_PAGE, offset=offset)
        page_docs = page.get("documents") or []
        page_meta = page.get("metadatas") or []
        if not page_docs:
            break
        for content, meta in zip(page_docs, page_meta):
            documents.append(Document(page_content=content, metadata=meta or {}))
        if len(page_docs) < FETCH_PAGE:
            break
        offset += FETCH_PAGE
    return documents


def build_retriever(collection_name: str):
    embeddings = get_embeddings(cfg.embed_model, cfg.ollama_url)
    vector_store = get_vector_store(str(cfg.chroma_dir), collection_name, embeddings)
    print(f"  Loading corpus for BM25 (paged, {FETCH_PAGE}/page)")
    documents = fetch_all_documents(vector_store)
    print(f"  Loaded {len(documents)} documents for BM25")
    bm25 = BM25Retriever.from_documents(documents, k=cfg.candidate_k)
    semantic = vector_store.as_retriever(search_kwargs={"k": cfg.candidate_k})
    ensemble = EnsembleRetriever(retrievers=[bm25, semantic], weights=[0.5, 0.5])
    model = HuggingFaceCrossEncoder(model_name="cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
    reranker = ScoringReranker(model=model, top_n=cfg.rerank_top_k)
    return ContextualCompressionRetriever(base_retriever=ensemble, base_compressor=reranker)


def run_rag(retriever, rows: list[dict], model: str) -> list[dict]:
    out = []
    for i, row in enumerate(rows, start=1):
        q = row["question"]
        print(f"    [{i}/{len(rows)}] {q[:80]}")
        docs = retriever.invoke(q)
        route = decide_route(docs)
        prompt = build_prompt(q, history=[], docs=docs, route=route)
        answer = get_chat_llm(model).invoke(prompt).content
        contexts = [d.page_content for d in docs]
        sources = [
            f"{d.metadata.get('source', 'unknown')}#p{d.metadata.get('page_number', d.metadata.get('page', '?'))}"
            for d in docs
        ]
        out.append({
            "id": row.get("id", ""),
            "question": q,
            "reference": row.get("reference", ""),
            "answer": answer,
            "contexts": "\n---CONTEXT---\n".join(contexts),
            "retrieved_sources": " | ".join(sources),
            "expected_pdf": row.get("pdf", ""),
            "expected_page": row.get("expected_page", ""),
            "route": route.value,
        })
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="eval/ragas_subset_dataset.csv")
    p.add_argument("--model", default=cfg.llm_model)
    p.add_argument("--experiments", default="",
                   help="comma-separated experiment names; empty = all")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--skip-ingest", action="store_true",
                   help="assume all named collections already exist")
    p.add_argument("--force-reingest", action="store_true",
                   help="re-ingest even if the collection is already populated")
    p.add_argument("--outdir", default="eval/chunking_results")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    outdir = ROOT / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    to_run = EXPERIMENTS
    if args.experiments:
        wanted = {n.strip() for n in args.experiments.split(",") if n.strip()}
        to_run = [e for e in EXPERIMENTS if e.name in wanted]
        missing = wanted - {e.name for e in to_run}
        if missing:
            raise SystemExit(f"unknown experiments: {sorted(missing)}")

    rows = load_rows(args.dataset, args.limit)

    print(f"Loading PDFs from {cfg.pdf_dir}")
    pdfs = load_pdf_pages(cfg.pdf_dir)
    print(f"Loaded {len(pdfs)} pages")

    completed = []
    for exp in to_run:
        print(f"\n{'=' * 64}\n[{exp.name}] splitter={exp.splitter} "
              f"chunk_size={exp.chunk_size} chunk_overlap={exp.chunk_overlap}\n{'=' * 64}")

        already = collection_has_docs(exp.collection_name)
        if args.skip_ingest:
            if not already:
                print(f"  --skip-ingest set but '{exp.collection_name}' is empty; skipping experiment.")
                continue
            print(f"  Using existing collection '{exp.collection_name}'")
        elif already and not args.force_reingest:
            print(f"  Collection '{exp.collection_name}' already populated; skipping ingest.")
        else:
            print(f"  Ingesting into '{exp.collection_name}'")
            n = ingest(exp, pdfs)
            print(f"  Stored {n} chunks")

        retriever = build_retriever(exp.collection_name)
        print(f"  Running RAG on {len(rows)} questions with model={args.model}")
        response_rows = run_rag(retriever, rows, args.model)

        responses_path = outdir / f"{exp.name}_responses.csv"
        write_csv(response_rows, responses_path)
        print(f"  Saved responses: {responses_path}")
        completed.append((exp.name, responses_path))

    if completed:
        print(f"\n{'=' * 64}\nDone. Responses saved:\n{'=' * 64}")
        for name, path in completed:
            print(f"  {name}: {path}")
        print("\nRun RAGAS scoring separately on these CSVs.")


if __name__ == "__main__":
    main()
