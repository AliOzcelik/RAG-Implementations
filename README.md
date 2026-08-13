# RAG over ML research papers

A local retrieval-augmented generation pipeline for a corpus of machine learning papers.
Everything runs on Ollama — no API keys, no cloud calls.

- **Retrieval** — hybrid BM25 + dense (Chroma), reranked by a cross-encoder that fills a
  character budget rather than a fixed chunk count.
- **Routing** — questions the corpus cannot answer fall back to the model's general
  knowledge instead of forcing a citation.
- **Follow-ups** — a condensation step rewrites "what were its results?" into a standalone
  query before retrieval.
- **Evaluation** — a hand-written 27-question gold set and a RAGAS harness for comparing
  chunking strategies. See [PERFORMANCE.md](PERFORMANCE.md).

## Results

27 questions, `qwen3.5:2b-mlx` generating, `gemma3:4b` judging, every configuration given the
same 4 000-character context budget.

| Metric | No RAG | 500/100 | 1000/200 | 1500/300 | semantic |
|---|---:|---:|---:|---:|---:|
| **answer_correctness** | **0.42** | 0.58 | 0.57 | 0.57 | **0.59** |
| answer_similarity | 0.70 | 0.83 | **0.85** | 0.84 | 0.84 |
| answer_relevancy | 0.19 | 0.66 | **0.69** | 0.68 | 0.64 |
| faithfulness | — | 0.95 | 0.94 | **0.98** | 0.92 |
| context_precision | — | 0.86 | 0.92 | 0.94 | **0.95** |
| context_recall | — | 0.94 | 0.96 | 0.96 | **0.98** |

**Retrieval works.** Every RAG configuration beats the bare model on every answer metric, and
all 12 paired comparisons clear the noise band (`answer_correctness` +0.14 to +0.17 ± ~0.07).

**Chunking does not separate.** All four strategies land within 0.012 of each other on
`answer_correctness` — invisible next to the +0.15 retrieval itself contributes. Default stays
`chunk_1000_overlap_200`: nothing beats it, and it rebuilds in ~100 s against 430 s for
semantic.

**The weak link is generation, not retrieval.** `faithfulness` 0.94 with
`answer_correctness` 0.57 means the system stays true to what it retrieved and still misses
the reference — so a larger generator is the next variable worth changing, not another
chunking strategy.

## Requirements

[Ollama](https://ollama.com) running locally, plus:

```bash
ollama pull qwen3.5:2b-mlx        # generator
ollama pull qwen3-embedding:0.6b  # embeddings
ollama pull gemma3:4b             # RAGAS judge (must not be a thinking model)
```

The cross-encoder reranker downloads from HuggingFace on first use.

## Setup

```bash
python -m venv venv
./venv/bin/pip install -r requirements.txt
```

## Build the index

`chroma_db/` is not in the repo — build it from the PDFs in `data/pdf`:

```bash
./venv/bin/python ingest.py
```

Re-running is safe: chunk ids are content-derived, so it upserts instead of duplicating.
Other strategies:

```bash
./venv/bin/python ingest.py --chunk-size 500 --chunk-overlap 100 \
  --chroma-dir chroma_db/chunk_500_overlap_100
./venv/bin/python ingest.py --splitter semantic --chroma-dir chroma_db/chroma_semantic
```

## Ask questions

```bash
./venv/bin/python chat.py
```

`/reset` clears the conversation, `exit` quits. Answers from the corpus cite source file and
page; off-topic questions are answered from general knowledge and labelled as such.

## Evaluate

```bash
# generate answers (--mode llm for the no-retrieval baseline)
./venv/bin/python evaluate/ragas_evaluate.py --mode rag --skip-ragas

# score them
./venv/bin/python evaluate/eval_results.py eval/responses_rag_<ts>.csv --out eval/scores.csv
```

`RAG_CHROMA_DIR=chroma_db/<name>` points a single run at a different index without editing
`config.py`.

## Layout

| Path | |
|---|---|
| `config.py` | all tunables — models, chunking, retrieval, budgets |
| `ingest.py` | PDF loading, chunking, embedding into Chroma |
| `retriever.py` | hybrid retrieval + budgeted cross-encoder reranking |
| `rag_chain.py` | prompt building, query condensation, answering |
| `router.py` | RAG vs general-knowledge decision |
| `chat.py` | CLI |
| `database.py` | SQLite chat persistence (unused by the CLI) |
| `evaluate/` | gold set, RAGAS harness, chunking experiments |
