# Retrieval and chunking evaluation

Five configurations measured on the same 27-question gold set with RAGAS: four chunking
strategies plus a no-retrieval baseline.

**Two findings, one solid and one negative:**

1. **Retrieval works, decisively.** Every RAG configuration beats the bare model on every
   answer-quality metric, and every one of those 12 comparisons clears the noise bar.
2. **Chunking strategy does not matter here.** All four strategies land within 0.012 of
   each other on `answer_correctness` — invisible next to the +0.15 that retrieval itself
   contributes.

## Setup

| Component | Value |
|---|---|
| Generator | `qwen3.5:2b-mlx` (Ollama), answers capped at 150 words |
| RAGAS judge | `gemma3:4b` (non-thinking, `format="json"`) |
| Embeddings | `qwen3-embedding:0.6b`, cosine, query-instruction prefix |
| Reranker | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, windowed max-pool |
| Context sizing | **4 000-character budget**, not a fixed chunk count |
| Retrieval | hybrid BM25 + dense, 0.5/0.5, `candidate_k=20` |
| Gold set | `eval/goldset.csv` — 27 questions, 3 per paper, hand-written references |

The character budget and the answer cap were introduced after the first run exposed a length
confound; see [v1, superseded](#v1-superseded-fixed-top_k) below. Measured context actually
delivered: 4 126 / 4 048 / 3 992 / 4 031 characters — a 1.03× spread, against 3.93× in v1.

## Indexes

| Strategy | Chunks | Median chars | Max chars | Ingest |
|---|---:|---:|---:|---:|
| `chunk_500_overlap_100` | 2 297 | 412 | 499 | ~100 s |
| `chunk_1000_overlap_200` | 1 128 | 875 | 999 | ~100 s |
| `chunk_1500_overlap_300` | 758 | 1 322 | 1 499 | ~100 s |
| `chroma_semantic` | 1 246 | 405 | 6 344 | 430 s |

## Results

| Metric | LLM (no RAG) | 500/100 | 1000/200 | 1500/300 | semantic |
|---|---:|---:|---:|---:|---:|
| **answer_correctness** | **0.4233** | 0.5829 | 0.5747 | 0.5729 | **0.5850** |
| answer_similarity | 0.6978 | 0.8315 | **0.8453** | 0.8351 | 0.8423 |
| answer_relevancy | 0.1948 | 0.6633 | **0.6920** | 0.6836 | 0.6354 |
| faithfulness | — | 0.9471 | 0.9438 | **0.9791** | 0.9232 |
| context_precision | — | 0.8620 | 0.9237 | 0.9383 | **0.9547** |
| context_recall | — | 0.9414 | 0.9630 | 0.9583 | **0.9815** |
| *mean answer length* | *526* | *687* | *670* | *926* | *1 506* |

Questions successfully scored, out of 27:

| Metric | LLM | 500/100 | 1000/200 | 1500/300 | semantic |
|---|---:|---:|---:|---:|---:|
| answer_correctness | 27 | 27 | 26 | 26 | **24** |
| answer_similarity | 27 | 27 | 27 | 26 | 25 |
| answer_relevancy | 27 | 27 | 27 | 27 | 25 |
| faithfulness | n/a | 27 | 27 | 27 | **24** |

## Finding 1 — retrieval works

Paired per-question differences, RAG minus the no-retrieval baseline, with a 2×SE band:

| Config | answer_correctness | answer_similarity | answer_relevancy |
|---|---|---|---|
| 500/100 | +0.160 ± 0.057 | +0.134 ± 0.048 | +0.469 ± 0.186 |
| 1000/200 | +0.146 ± 0.076 | +0.148 ± 0.044 | +0.497 ± 0.188 |
| 1500/300 | +0.144 ± 0.075 | +0.135 ± 0.046 | +0.489 ± 0.196 |
| semantic | +0.166 ± 0.074 | +0.146 ± 0.054 | +0.462 ± 0.198 |

**All 12 differences exceed their error band.** This is the only unambiguous result in the
whole study.

The `answer_relevancy` gap is the largest: 0.195 → ~0.68. The bare model drifts off-topic or
declines to answer on most questions, which is expected — the gold set asks about specific
paper internals (Atlas's retriever losses, CRAG's evaluator model, Engram's benchmark
deltas) that a 2B model has no reason to have memorised.

## Finding 2 — chunking strategy does not separate

`answer_correctness`, the metric that compares against the hand-written references, spans
**0.5729 to 0.5850** across all four strategies. Paired against the 1000/200 baseline, the
only difference outside the noise band in the whole matrix is `context_precision` for
500/100 (−0.062 ± 0.061) — and that is one result out of twelve comparisons, so multiple
testing alone would likely account for it.

Retrieval contributes +0.15 to `answer_correctness`. Chunking contributes 0.012. The choice
of chunking strategy is, on this corpus and this gold set, not a decision worth optimising.

## Recommendation

**Keep `chunk_1000_overlap_200`** — not because it wins, but because nothing beats it and it
is the cheapest to work with: ~100 s to rebuild against 430 s for semantic, and the fewest
judge failures.

**`chroma_semantic`** matches it on quality but costs 4× the ingest time, produces
6 344-character outlier chunks, and loses the most measurements (24/27 on two metrics). Its
answers stay long (1 506 chars against 670) even with the 150-word cap, which is what drags
its `answer_relevancy` to last place.

**`chunk_500_overlap_100`** carries the only statistically real deficit (`context_precision`)
and is the one to drop.

## The next experiment is not chunking

`faithfulness` is 0.94 while `answer_correctness` is 0.57. The system stays faithful to what
it retrieved and still lands far from the reference answer — so retrieval is not the weak
link, generation is. The obvious next variable is a **larger generator model**, not another
chunking strategy.

Secondary: the gold set is still the binding constraint on resolution. At n=27 a difference
must be roughly ±0.06 on `answer_correctness` to be visible. 80–100 questions would halve
that.

## Reproducing

```bash
# build an index
./venv/bin/python -u ingest.py --chunk-size 1000 --chunk-overlap 200 \
  --chroma-dir chroma_db/chunk_1000_overlap_200
./venv/bin/python -u ingest.py --splitter semantic --chroma-dir chroma_db/chroma_semantic

# generate answers against a specific index (--mode llm for the baseline)
RAG_CHROMA_DIR=chroma_db/chroma_semantic \
./venv/bin/python -u evaluate/ragas_evaluate.py --mode rag --tag semantic --skip-ragas

# score them; the script picks metrics based on whether contexts are present
./venv/bin/python evaluate/eval_results.py eval/responses_rag_semantic_<ts>.csv \
  --out eval/v2_scores_semantic.csv
```

Score files for this run: `eval/v2_scores_{llm,500_100,1000_200,1500_300,semantic}.csv`.

## Known issues

- **The judge must not be a thinking model.** `qwen3.5:*` emits reasoning traces instead of
  the JSON RAGAS expects, and every scoring job burned the full 600 s timeout. `format="json"`
  on the judge cut a 5-question run from >180 s of timeouts to 19 s.
- **`llama3.2:3b` is too weak to judge** — it answered the question or echoed the prompt back
  instead of emitting the schema.
- **Ollama drops embedding requests containing very long single texts.** A 3 347-character
  CJK-heavy table in `DeepSeek_V4.pdf` overran the embedding context and returned `EOF`;
  `BatchedOllamaEmbeddings` truncates inputs at 2 000 characters.
- **`SemanticChunker` defaults are unusable.** At the library default (95th percentile) one
  chunk absorbed 79% of a paper and the rest were 7-character fragments. Settings used:
  `breakpoint_threshold_amount=60, min_chunk_size=250`.
- **All indexes still contain 2-character chunks.** `min_chunk_size` does not eliminate them.
  Present in every strategy, so they do not skew the comparison.
- **Semantic answers ignore the 150-word cap** (1 506 chars vs 670). Large chunks appear to
  push the generator toward longer output regardless of instruction.

---

# v1 (superseded): fixed `top_k`

Everything below is the **first run**, before the character budget and the answer-length cap.
It used a fixed `rerank_top_k=5`, which meant strategies with larger chunks silently sent the
generator up to 3.9× more text than strategies with small ones. Its score tables are not
comparable to the results above and its ranking conclusions do not hold.

It is kept because the measurement biases it exposed are what motivated the current design,
and the three appendices document how each was identified.

CHUNK_SIZE 1000 OEVRLAP 200, qwen3.5:2b-mlx, judge is gemma3:4b
{'faithfulness': 0.9658, 'answer_relevancy': 0.8484, 'context_precision': 0.9097, 'context_recall': 0.9815}
Saved: eval/scores_rag_gemma.csv

CHUNK_SIZE 500 OEVRLAP 100, qwen3.5:2b-mlx, judge is gemma3:4b
{'faithfulness': 0.8902, 'answer_relevancy': 0.6781, 'context_precision': 0.8897, 'context_recall': 0.9475}
Saved: eval/scores_rag_gemma_500_100.csv

CHUNK_SIZE 1500 OEVRLAP 300, qwen3.5:2b-mlx, judge is gemma3:4b
{'faithfulness': 0.9688, 'answer_relevancy': 0.8205, 'context_precision': 0.9059, 'context_recall': 1.0000}
Saved: eval/scores_rag_gemma_1500_300.csv

Semantic Chunking
{'faithfulness': 0.9526, 'answer_relevancy': 0.8754, 'context_precision': 0.9323, 'context_recall': 0.9841}
Saved: eval/scores_rag_gemma_semantic.csv





******************************************************************************************

❯ semantic chunking seems to be best. what do you think? provide short answer

Kısa cevap: hayır, veriler bunu desteklemiyor — ve semantic'in yüksek görünmesinin bir sebebi var. Kontrol edeyim:

  Ran 1 shell command

Veriler bunu desteklemiyor. Semantic'in "kazandığı" iki metrikteki fark kendi hata bandının içinde: answer_relevancy +0.027 ± 0.081, context_precision +0.023 ± 0.074.

Daha önemlisi, aynı sorularda karşılaştırınca avantaj kayboluyor:

┌───────────────────────────────┬────────┐
│         faithfulness          │ değer  │
├───────────────────────────────┼────────┤
│ semantic (skorladığı 18 soru) │ 0.9526 │
├───────────────────────────────┼────────┤
│ baseline aynı 18 soruda       │ 0.9691 │
└───────────────────────────────┴────────┘

Yani eşit koşulda semantic biraz daha kötü. Ortalama tablosundaki 0.9526 vs 0.9658 farkı farklı soru altkümelerinden geliyordu; düzeltince yön değişmiyor.

Buna karşılık ölçülebilir dezavantajları var: ingest 430s vs ~100s, faithfulness ölçümlerinin 1/3'ü kayıp (18/27), ve 6344 karakterlik aykırı chunk'lar üretiyor.

Özet: semantic kötü değil — ama "en iyi" diyecek kanıt yok, maliyeti belirgin yüksek. 1000/200'de kalırdım. Semantic'e gerçekten şans vermek istersen önce gold set'i 80–100 soruya çıkar; şu anki 27 soruyla hangi stratejinin kazandığını söylemek mümkün değil.

---

## Appendix: like-for-like comparison on semantic's scored questions

Added after the observation that semantic chunking looked best on the headline table.

The four columns in [RAGAS scores](#ragas-scores) are averaged over **different question
sets**, because the judge failed on a different subset for each strategy. Semantic lost the
most: 18/27 on faithfulness and 21/27 on context_recall. To remove that confound, each
metric below is restricted to exactly the questions semantic managed to score, and all four
strategies are averaged over that same subset.

### faithfulness — semantic scored 18/27

| Strategy | Mean on those questions | n |
|---|---:|---:|
| 500/100 | 0.8756 | 17 |
| **1000/200** | **0.9691** | 18 |
| 1500/300 | 0.9531 | 16 |
| semantic | 0.9526 | 18 |

### answer_relevancy — semantic scored 27/27

| Strategy | Mean on those questions | n |
|---|---:|---:|
| 500/100 | 0.6781 | 27 |
| 1000/200 | 0.8484 | 27 |
| 1500/300 | 0.8205 | 27 |
| **semantic** | **0.8754** | 27 |

### context_precision — semantic scored 27/27

| Strategy | Mean on those questions | n |
|---|---:|---:|
| 500/100 | 0.8897 | 27 |
| 1000/200 | 0.9097 | 27 |
| 1500/300 | 0.9059 | 27 |
| **semantic** | **0.9323** | 27 |

### context_recall — semantic scored 21/27

| Strategy | Mean on those questions | n |
|---|---:|---:|
| 500/100 | 0.9722 | 21 |
| 1000/200 | 0.9762 | 21 |
| **1500/300** | **1.0000** | 21 |
| semantic | 0.9841 | 21 |

### What this changes

On faithfulness the headline table showed semantic at 0.9526 against a baseline of 0.9658 —
but those came from different question sets. Compared on the identical 18 questions, the
baseline scores **0.9691**, so semantic is behind by 0.0165 rather than 0.0132. The
direction does not flip, but the comparison is now honest.

Semantic keeps its two nominal wins (answer_relevancy, context_precision) even on the
matched subset, and those two metrics were scored 27/27 for every strategy, so no subset
correction applies to them. Their margins over the baseline remain inside the noise band
(+0.027 ± 0.081 and +0.023 ± 0.074).

**The recommendation is unchanged.** Semantic is not measurably better than
`chunk_1000_overlap_200` on any metric, is measurably behind on faithfulness when compared
like-for-like, and costs 4× the ingest time while losing a third of its own faithfulness
measurements. The verdict at n=27 is "indistinguishable, and more expensive" — not "best".


---

## Appendix: `context_recall` is confounded by context length

Added after questioning why `chunk_1500_overlap_300` scored exactly 1.0000 on every one of
the 27 questions. It is not a bug, but it does mean the metric cannot be used to rank
chunk sizes.

### The pattern

| Strategy | Avg chars sent to judge | `context_recall` values |
|---|---:|---|
| 500/100 | 2 026 | 0.5×1, 0.667×2, 0.75×1, 1.0×23 |
| 1000/200 | 4 281 | 0.5×1, 1.0×26 |
| 1500/300 | 6 492 | **1.0×27** |
| semantic | 7 968 | 0.667×1, 1.0×20 |

`context_recall` rises monotonically with how much text the retriever hands over.

### Why

RAGAS computes `context_recall` by asking whether each sentence of the reference answer is
attributable to the retrieved context. `rerank_top_k` is fixed at 5 **chunks**, not at a
character budget — so a strategy with larger chunks ships more text for the same k, and more
text mechanically covers more of the reference. 1500/300 sends 3.2× the characters that
500/100 does and reaches the ceiling.

This is the metric working as designed. It is still the wrong instrument here, because
across these four runs chunk size and context volume are the same variable.

### What it invalidates

- **1500/300's `context_recall` win is not a retrieval-quality result.** It reflects volume.
- **500/100's low `context_recall` (0.9475) is likewise not a quality deficit** — it simply
  retrieves less text.
- `context_precision` tracks context length too (0.8897 → 0.9323 as chars go 2 026 → 7 968),
  so it is not a clean control either. It does not saturate, which makes it the less
  damaged of the two, but it should not be read as length-independent. With only four
  configurations there are too few points to separate a length effect from a real one.

That leaves `answer_relevancy` and `faithfulness` as the least length-coupled metrics in
this comparison — and neither separates the strategies beyond noise, which is the finding
already recorded above.

### How to measure recall fairly

Equalise the context volume rather than the chunk count: set `rerank_top_k` per strategy so
each run sends roughly the same number of characters to the generator (~4 000 would match
the current baseline), or replace top-k with a character-budget cutoff in the reranker. Then
every strategy competes at equal volume and `context_recall` measures retrieval rather than
chunk size.


---

## Appendix: which metrics the length bias reaches

Added after asking whether the `context_recall` confound applies to the other three metrics.
It applies to two of them; one is structurally immune.

### What each metric actually reads

| Metric | Inputs | Sees retrieved context |
|---|---|---|
| `context_recall` | reference + **retrieved_contexts** + question | yes |
| `context_precision` | reference + **retrieved_contexts** + question | yes |
| `faithfulness` | response + **retrieved_contexts** + question | yes |
| `answer_relevancy` | response + question | **no** |

`answer_relevancy` never receives the retrieved chunks. It generates questions from the
answer and compares their embeddings to the original question. Chunk size cannot reach it
except through the answer itself, which makes it **the cleanest metric in this comparison**.

### Observed behaviour

| Strategy | Ctx chars | faithfulness | answer_relevancy | context_precision | context_recall |
|---|---:|---:|---:|---:|---:|
| 500/100 | 2 026 | 0.8902 | 0.6781 | 0.8897 | 0.9475 |
| 1000/200 | 4 281 | 0.9658 | 0.8484 | 0.9097 | 0.9815 |
| 1500/300 | 6 492 | 0.9688 | 0.8205 | 0.9059 | 1.0000 |
| semantic | 7 968 | 0.9526 | 0.8754 | 0.9323 | 0.9841 |

`context_recall` is monotone in context length. `context_precision` trends the same way but
does not saturate. `faithfulness` should be biased in theory — more context makes a claim
more likely to be supported — but the observed values are not monotone (they fall again at
semantic), so length is not the dominant term there.

### A second, sneakier bias: survivorship

The judge fails more often as context grows, so **which questions enter the average** is
itself a function of context length:

| Ctx chars | faithfulness scored |
|---:|---:|
| 2 026 | 26/27 |
| 4 281 | 27/27 |
| 6 492 | 24/27 |
| 7 968 | **18/27** |

This is independent of the metric's value and is only partly controlled by the matched-subset
appendix above.

### A third: answer length co-varies with chunk size

Mean answer length is ~850 characters for 500/100 and 1000/200, but 1309 for 1500/300 and
1131 for semantic. Longer answers make more claims, which gives `faithfulness` more chances
to find an unsupported one and `answer_relevancy` more chance to look unfocused. Chunk size
influences both metrics through this path even where it does not touch them directly.

## How to evaluate the three affected metrics without the bias

None of these needs new machinery — they are matters of experimental design.

1. **Equalise context volume, not chunk count.** This is the root fix and it removes the
   confound from all three at once. Tune `rerank_top_k` per strategy so every run ships
   roughly the same number of characters (~10 / 5 / 3 / 2-3 for 500/100 / 1000/200 /
   1500/300 / semantic), or cut the reranker on a character budget instead of a count.
   Everything must then be regenerated and rescored, since the generator's input changes.

2. **Cap answer length.** Instruct the generator to answer in a fixed budget (e.g. under 150
   words). This removes the answer-length path into `faithfulness` and `answer_relevancy`,
   and shortens the judge's prompts, which also reduces the survivorship problem.

3. **Fix the judge before trusting `faithfulness`.** Its failures are what create the
   survivorship bias. A larger non-thinking judge, or the same judge fed shorter answers,
   would push the scored count back to 27/27 for every strategy. Until then, compare
   `faithfulness` only on the matched subset, never on raw column means.

4. **Report `context_precision` and `context_recall` alongside the volume they were measured
   at.** They are meaningful when comparing two runs at equal context volume, and misleading
   otherwise. In this table they mostly restate "how much text was retrieved".

5. **Treat `answer_relevancy` as the primary signal for chunk-size questions**, since it is
   the only one length cannot reach directly — with the caveat from point 2 that answer
   length still leaks in.

Ranked by effort-to-value: cap the answer length first (cheap, helps three problems at
once), then equalise context volume, and only then expand the gold set — though the gold set
remains the binding constraint on whether *any* difference clears the noise bar.
