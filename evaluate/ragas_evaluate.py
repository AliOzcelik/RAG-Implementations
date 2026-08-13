from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import Config
from ragas_compat import install_langchain_vertexai_shim
from rag_chain import build_prompt, get_chat_llm, get_retriever
from router import decide_route


cfg = Config()
install_langchain_vertexai_shim()


# Metrics that need retrieved contexts can only score the RAG arm; the bare-LLM
# arm is scored on answer_correctness so the two arms stay comparable.
RAG_METRICS = "faithfulness,answer_relevancy,context_precision,context_recall,answer_correctness"
LLM_METRICS = "answer_correctness,answer_similarity"

LLM_SYSTEM_PROMPT = (
    "You are answering questions about machine learning research papers from "
    "your own knowledge. Answer clearly and concisely. If you do not know, say so. "
    "Answer in at most 150 words."   # same cap as the RAG arm, so the two compare
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run this RAG app over the gold set and score it with RAGAS.")
    parser.add_argument("--dataset", default="eval/goldset.csv")
    parser.add_argument("--mode", default="both", choices=["rag", "llm", "both"],
                        help="rag = retrieval pipeline, llm = same model with no retrieval, both = compare.")
    parser.add_argument("--out-dir", default="eval")
    parser.add_argument("--model", default=cfg.llm_model, help="Ollama generator model.")
    parser.add_argument("--evaluator-model", default=cfg.judge_model, help="Ollama model used by RAGAS as judge.")
    parser.add_argument("--limit", type=int, default=0, help="Evaluate only the first N rows.")
    parser.add_argument("--tag", default="", help="Label written into the summary, e.g. a chunking strategy name.")
    parser.add_argument("--metrics", default="", help="Override the metric list for every arm.")
    parser.add_argument("--workers", type=int, default=4,
                        help="Parallel judge calls. Ollama serialises anyway, but this overlaps prompt building.")
    parser.add_argument("--skip-ragas", action="store_true",
                        help="Only generate answers and retrieval stats, no LLM judge.")
    return parser.parse_args()


def load_rows(path: str, limit: int) -> list[dict]:
    full = Path(path) if Path(path).is_absolute() else ROOT / path
    with open(full, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows[:limit] if limit else rows


def run_rag(question: str, model: str) -> dict:
    docs = get_retriever().invoke(question)
    route = decide_route(docs)
    prompt = build_prompt(question, history=[], docs=docs, route=route)
    response = get_chat_llm(model).invoke(prompt)
    return {
        "answer": response.content,
        "contexts": [doc.page_content for doc in docs],
        "sources": [
            f"{doc.metadata.get('source', 'unknown')}#p{doc.metadata.get('page_number', '?')}"
            for doc in docs
        ],
        "retrieved_pdfs": [doc.metadata.get("source", "") for doc in docs],
        "route": route.value,
    }


def run_llm(question: str, model: str) -> dict:
    prompt = f"{LLM_SYSTEM_PROMPT}\n\nQuestion: {question}\nAnswer:"
    response = get_chat_llm(model).invoke(prompt)
    return {"answer": response.content, "contexts": [], "sources": [], "retrieved_pdfs": [], "route": "llm"}


def generate(rows: list[dict], mode: str, model: str) -> list[dict]:
    runner = run_rag if mode == "rag" else run_llm
    out = []
    for i, row in enumerate(rows, start=1):
        question = row["question"]
        print(f"[{mode}] [{i}/{len(rows)}] {row.get('id', '')} {question[:80]}")
        result = runner(question, model)
        out.append({
            "id": row.get("id", ""),
            "question": question,
            "reference": row.get("reference", ""),
            "answer": result["answer"],
            "contexts": "\n---CONTEXT---\n".join(result["contexts"]),
            "retrieved_sources": " | ".join(result["sources"]),
            "expected_pdf": row.get("pdf", ""),
            "expected_page": row.get("expected_page", ""),
            "route": result["route"],
            "pdf_hit": int(row.get("pdf", "") in result["retrieved_pdfs"]),
        })
    return out


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def import_metrics(names: list[str]):
    try:
        from ragas import metrics as ragas_metrics
    except ModuleNotFoundError as e:
        raise SystemExit("RAGAS is not installed. Run: venv/bin/pip install ragas datasets") from e

    resolved = []
    for name in names:
        metric = getattr(ragas_metrics, name, None)
        if metric is None:
            raise SystemExit(f"Unknown RAGAS metric: {name}")
        resolved.append(metric)
    return resolved


def make_judge(model: str, workers: int):
    from langchain_ollama import ChatOllama, OllamaEmbeddings
    from ragas.llms import LangchainLLMWrapper
    from ragas.run_config import RunConfig

    run_config = RunConfig(timeout=600, max_workers=workers, max_retries=1, max_wait=10)
    # format="json" stops the judge wrapping its output in prose/markdown fences,
    # which RAGAS cannot parse and retries on until it hits the run timeout.
    judge = ChatOllama(model=model, base_url=cfg.ollama_url, temperature=0, format="json")
    embeddings = OllamaEmbeddings(model=cfg.embed_model, base_url=cfg.ollama_url)
    return LangchainLLMWrapper(judge, run_config=run_config), embeddings, run_config


def run_ragas(response_rows: list[dict], metric_names: list[str], evaluator_model: str, workers: int):
    from datasets import Dataset
    from ragas import evaluate

    dataset = Dataset.from_list([
        {
            "question": row["question"],
            "answer": row["answer"],
            "contexts": row["contexts"].split("\n---CONTEXT---\n") if row["contexts"] else [],
            "ground_truth": row["reference"],
        }
        for row in response_rows
    ])

    judge, embeddings, run_config = make_judge(evaluator_model, workers)
    return evaluate(
        dataset=dataset,
        metrics=import_metrics(metric_names),
        llm=judge,
        embeddings=embeddings,
        run_config=run_config,
        raise_exceptions=False,
        batch_size=1,
    )


def retrieval_stats(rows: list[dict]) -> dict:
    total = len(rows)
    hits = sum(row["pdf_hit"] for row in rows)
    routed_rag = sum(row["route"] == "rag" for row in rows)
    return {"pdf_hit_rate": hits / total if total else 0.0,
            "routed_to_rag": routed_rag / total if total else 0.0}


def main() -> None:
    args = parse_args()
    rows = load_rows(args.dataset, args.limit)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = ROOT / args.out_dir
    modes = ["rag", "llm"] if args.mode == "both" else [args.mode]
    summary = {}

    print(f"Dataset: {args.dataset} ({len(rows)} questions) | generator: {args.model}")

    for mode in modes:
        response_rows = generate(rows, mode, args.model)
        label = f"{mode}_{args.tag}" if args.tag else mode
        responses_path = out_dir / f"responses_{label}_{stamp}.csv"
        write_csv(response_rows, responses_path)
        print(f"\nSaved answers: {responses_path}")

        summary[mode] = {}
        if mode == "rag":
            summary[mode].update(retrieval_stats(response_rows))

        if args.skip_ragas:
            continue

        metric_names = [m.strip() for m in
                        (args.metrics or (RAG_METRICS if mode == "rag" else LLM_METRICS)).split(",") if m.strip()]
        print(f"\nScoring [{mode}] with: {', '.join(metric_names)}")
        scores = run_ragas(response_rows, metric_names, args.evaluator_model, args.workers)

        scores_df = scores.to_pandas()
        scores_path = out_dir / f"scores_{label}_{stamp}.csv"
        scores_df.to_csv(scores_path, index=False)
        print(f"Saved scores: {scores_path}")

        for name in metric_names:
            if name in scores_df.columns:
                summary[mode][name] = float(scores_df[name].mean(skipna=True))

    print("\n" + "=" * 70)
    print(f"SUMMARY  dataset={Path(args.dataset).name}  model={args.model}" + (f"  tag={args.tag}" if args.tag else ""))
    print("=" * 70)
    for mode, values in summary.items():
        print(f"\n[{mode}]")
        for name, value in values.items():
            print(f"  {name:20} {value:.4f}")


if __name__ == "__main__":
    main()
