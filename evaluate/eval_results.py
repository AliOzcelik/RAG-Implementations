import argparse
import sys
from pathlib import Path

import pandas as pd
from datasets import Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import Config
from ragas_compat import install_langchain_vertexai_shim

install_langchain_vertexai_shim()

from ragas import evaluate
from ragas.metrics import (answer_correctness, answer_relevancy, answer_similarity,
                           context_precision, context_recall, faithfulness)
from ragas.llms import LangchainLLMWrapper
from ragas.run_config import RunConfig
from langchain_ollama import ChatOllama, OllamaEmbeddings

cfg = Config()
run_config = RunConfig(timeout=600, max_workers=1, max_retries=1, max_wait=10)

parser = argparse.ArgumentParser(description="Score an already-generated responses CSV with RAGAS.")
parser.add_argument("responses_csv", help="CSV written by ragas_evaluate.py")
parser.add_argument("--out", default=str(ROOT / "eval" / "ragas_results.csv"))
args = parser.parse_args()

rows = pd.read_csv(args.responses_csv)
records = [
    {
        "question": row["question"],
        "answer": row["answer"],
        "contexts": row["contexts"].split("\n---CONTEXT---\n") if pd.notna(row["contexts"]) else [],
        "ground_truth": row["reference"],
    }
    for _, row in rows.iterrows()
]

# The no-retrieval arm has no contexts, so the context-based metrics cannot run
# on it. answer_correctness works for both arms and is what makes them comparable.
has_contexts = any(record["contexts"] for record in records)
metrics = [answer_relevancy, answer_correctness, answer_similarity]
if has_contexts:
    metrics = [faithfulness, answer_relevancy, context_precision, context_recall,
               answer_correctness, answer_similarity]

print(f"{len(records)} rows | contexts: {'yes' if has_contexts else 'no (llm-only arm)'}")
print("metrics:", ", ".join(m.name for m in metrics))

dataset = Dataset.from_list(records)
judge_llm = LangchainLLMWrapper(
    # format="json" stops the judge wrapping its output in prose/markdown fences,
    # which RAGAS cannot parse and retries on until it hits the run timeout.
    ChatOllama(model=cfg.judge_model, base_url=cfg.ollama_url, temperature=0, format="json"),
    run_config=run_config,
)
judge_embeddings = OllamaEmbeddings(model=cfg.embed_model, base_url=cfg.ollama_url)

scores = evaluate(
    dataset,
    metrics=metrics,
    llm=judge_llm,
    embeddings=judge_embeddings,
    run_config=run_config,
    raise_exceptions=False,
    batch_size=1,
)

print(scores)
scores_df = scores.to_pandas()
scores_df.to_csv(args.out, index=False)

print("\nscored / total per metric:")
for metric in metrics:
    if metric.name in scores_df.columns:
        column = scores_df[metric.name]
        print(f"  {metric.name:22} {column.notna().sum():3d}/{len(column)}   mean={column.mean(skipna=True):.4f}")

print(f"\nSaved: {args.out}")
