"""Hand-written evaluation set: 3 questions per paper in data/pdf.

Each reference answer is grounded in the paper itself; page numbers point at
where the claim is stated. Run this module to (re)write eval/goldset.csv.
"""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "eval" / "goldset.csv"


QUESTIONS = [
    # --- Advancing Reasoning in Large Language Models ---
    {
        "pdf": "Advancing Reasoning in Large Language Models, Promising Methods and Approaches.pdf",
        "expected_page": 1,
        "question": "Into which three broad categories does the survey on advancing reasoning in LLMs group existing techniques?",
        "reference": "The survey groups techniques into three categories: prompting strategies, architectural innovations, and learning paradigms. Prompting strategies include Chain-of-Thought reasoning, Self-Consistency and Tree-of-Thought reasoning. Architectural innovations include retrieval-augmented models, modular reasoning networks and neuro-symbolic integration. Learning paradigms include fine-tuning with reasoning-specific datasets, reinforcement learning, and self-supervised reasoning objectives.",
    },
    {
        "pdf": "Advancing Reasoning in Large Language Models, Promising Methods and Approaches.pdf",
        "expected_page": 3,
        "question": "How does Self-Consistency differ from plain Chain-of-Thought prompting, and what does Tree-of-Thought add on top?",
        "reference": "Chain-of-Thought prompting makes the model produce explicit intermediate reasoning steps before its final answer. Self-Consistency keeps that idea but samples several independent reasoning paths for the same question and selects the most frequent final answer by majority vote, which cancels out individual faulty chains. Tree-of-Thought goes further by structuring reasoning as a tree of alternative partial thoughts that can be explored, evaluated and backtracked over via search, instead of committing to a single linear chain.",
    },
    {
        "pdf": "Advancing Reasoning in Large Language Models, Promising Methods and Approaches.pdf",
        "expected_page": 1,
        "question": "What open challenges in LLM reasoning does the survey highlight?",
        "reference": "The survey highlights hallucinations, robustness, and reasoning generalization across diverse tasks as key open challenges. It also points to the difficulty of evaluating reasoning properly, and reviews the evaluation frameworks used to assess reasoning ability in LLMs.",
    },

    # --- Agentic RAG survey ---
    {
        "pdf": "Agentic_RAG_survey.pdf",
        "expected_page": 1,
        "question": "Which agentic design patterns does the Agentic RAG survey say are embedded into the RAG pipeline?",
        "reference": "The survey identifies four agentic design patterns: reflection, planning, tool use, and multi-agent collaboration. Autonomous agents use these patterns to dynamically manage retrieval strategies, iteratively refine contextual understanding, and adapt workflows through operational structures that range from sequential steps to adaptive collaboration.",
    },
    {
        "pdf": "Agentic_RAG_survey.pdf",
        "expected_page": 1,
        "question": "On which axes does the Agentic RAG survey build its taxonomy of architectures?",
        "reference": "The taxonomy is organised along four axes: agent cardinality, control structure, autonomy, and knowledge representation. The survey uses this taxonomy to compare design trade-offs across existing Agentic RAG frameworks.",
    },
    {
        "pdf": "Agentic_RAG_survey.pdf",
        "expected_page": 1,
        "question": "What limitations of traditional RAG systems motivate Agentic RAG?",
        "reference": "LLMs rely on static training data, so they produce outdated or inaccurate answers to dynamic, real-time queries. RAG addresses this by adding real-time retrieval, but traditional RAG systems are still constrained by static workflows and lack the adaptability needed for multi-step reasoning and complex task management. Agentic RAG overcomes this by embedding autonomous agents into the pipeline so retrieval and workflow decisions become dynamic.",
    },

    # --- Atlas ---
    {
        "pdf": "Atlas, Few-shot Learning with Retrieval Augmented Language Models.pdf",
        "expected_page": 2,
        "question": "What retriever and reader architecture does Atlas use?",
        "reference": "Atlas pairs a general-purpose dense retriever with a sequence-to-sequence reader. The retriever uses a dual-encoder architecture based on Contriever, which embeds the query and the documents separately. The retrieved documents are then processed together with the current context by a T5-based sequence-to-sequence model using the Fusion-in-Decoder architecture, which encodes each document separately and fuses them in the decoder. The paper finds that jointly pre-training the retriever and the reader is crucial for few-shot performance.",
    },
    {
        "pdf": "Atlas, Few-shot Learning with Retrieval Augmented Language Models.pdf",
        "expected_page": 5,
        "question": "Which loss functions does Atlas study for training the retriever with signal from the language model?",
        "reference": "Atlas studies four objectives that train the retriever using the language model as the source of supervision: Attention Distillation (ADist), which uses the reader's cross-attention scores over documents as a proxy for document importance; EMDR-squared, an expectation-maximisation style objective applied at the token level; Perplexity Distillation (PDist), which trains the retriever to predict how much each document improves the language model's perplexity of the output; and Leave-one-out Perplexity Distillation (LOOP), which scores a document by how much worse the prediction becomes when that document is removed from the top-k set.",
    },
    {
        "pdf": "Atlas, Few-shot Learning with Retrieval Augmented Language Models.pdf",
        "expected_page": 1,
        "question": "What result does Atlas report on Natural Questions in the 64-shot setting?",
        "reference": "Atlas reaches over 42% accuracy on Natural Questions using only 64 training examples. This outperforms a 540B-parameter model by 3% despite Atlas having 50 times fewer parameters, which supports the paper's claim that few-shot learning does not require storing vast knowledge in the model's own parameters.",
    },

    # --- Corrective RAG ---
    {
        "pdf": "Corrective Retrieval Augmented Generation.pdf",
        "expected_page": 2,
        "question": "What are the three actions CRAG's retrieval evaluator can trigger, and what happens for each?",
        "reference": "CRAG's lightweight retrieval evaluator assesses the overall quality of the retrieved documents for a query and returns a confidence degree that is quantified into three actions: Correct, Incorrect, and Ambiguous. If Correct is triggered, the retrieved documents are refined into more precise knowledge strips through knowledge decomposition, filtering and recomposition. If Incorrect is triggered, the retrieved documents are discarded and large-scale web search is used instead as a complementary knowledge source. Ambiguous is the middle case, where both the refined internal documents and web search results are combined.",
    },
    {
        "pdf": "Corrective Retrieval Augmented Generation.pdf",
        "expected_page": 4,
        "question": "Which model is used to initialise CRAG's retrieval evaluator, and why was a lightweight model chosen?",
        "reference": "The retrieval evaluator is initialised from T5-large and then fine-tuned. T5-large has about 0.77B parameters, which is far smaller than contemporary LLMs, so the evaluator adds little cost compared with the generator; the paper notes that fine-tuning T5-large takes much less memory than running LLaMA-2 7B inference. Keeping the evaluator lightweight is what lets CRAG stay plug-and-play on top of existing RAG pipelines.",
    },
    {
        "pdf": "Corrective Retrieval Augmented Generation.pdf",
        "expected_page": 2,
        "question": "What is CRAG's decompose-then-recompose algorithm for, and on which datasets was CRAG evaluated?",
        "reference": "The decompose-then-recompose algorithm removes redundant and irrelevant context from retrieved documents: it breaks documents into fine-grained knowledge strips, filters out the irrelevant ones, and recomposes the remaining key information, so the generator sees less noise. CRAG was evaluated on four datasets: PopQA (short-form generation), Biography (long-form generation), PubHealth (true-or-false questions) and Arc-Challenge (multiple choice), and was plugged into both standard RAG and Self-RAG.",
    },

    # --- DeepSeekMath ---
    {
        "pdf": "DeepSeekMath.pdf",
        "expected_page": 2,
        "question": "How does Group Relative Policy Optimization (GRPO) differ from PPO?",
        "reference": "GRPO is a variant of PPO that foregoes the critic (value) model. Instead of learning a separate value network to estimate the baseline, it samples a group of outputs for the same prompt and estimates the baseline from the group's scores, using the relative advantage within the group. Dropping the critic, which in PPO is typically as large as the policy model, significantly reduces memory usage and training resources.",
    },
    {
        "pdf": "DeepSeekMath.pdf",
        "expected_page": 1,
        "question": "What scores does DeepSeekMath 7B achieve on the MATH benchmark?",
        "reference": "DeepSeekMath 7B scores 51.7% on the competition-level MATH benchmark without external toolkits or voting techniques, approaching the performance of Gemini-Ultra and GPT-4. With self-consistency over 64 samples it reaches 60.9% on MATH. During the reinforcement learning phase GRPO lifted the instruct model from 46.8% to 51.7% on MATH and from 82.9% to 88.2% on GSM8K.",
    },
    {
        "pdf": "DeepSeekMath.pdf",
        "expected_page": 1,
        "question": "What data and base model was DeepSeekMath 7B built from?",
        "reference": "DeepSeekMath 7B continues pre-training from DeepSeek-Coder-Base-v1.5 7B on 120B math-related tokens sourced from Common Crawl, together with natural language and code data. The paper attributes its mathematical ability partly to this meticulously engineered data selection pipeline that harvests publicly available web data, and partly to GRPO.",
    },

    # --- DeepSeek-R1 ---
    {
        "pdf": "DeepSeek_R1.pdf",
        "expected_page": 1,
        "question": "How was DeepSeek-R1-Zero trained, and what problems did it exhibit?",
        "reference": "DeepSeek-R1-Zero was trained with large-scale reinforcement learning directly on the base model, without supervised fine-tuning as a preliminary step. Through RL it naturally developed powerful reasoning behaviours such as long chains of thought and self-verification. However, it suffered from poor readability and language mixing in its outputs.",
    },
    {
        "pdf": "DeepSeek_R1.pdf",
        "expected_page": 1,
        "question": "What does DeepSeek-R1 add over DeepSeek-R1-Zero, and how does it compare to OpenAI-o1-1217?",
        "reference": "DeepSeek-R1 addresses R1-Zero's readability and language-mixing problems by introducing multi-stage training with cold-start data collected before the reinforcement learning phase. With this pipeline, DeepSeek-R1 achieves performance comparable to OpenAI-o1-1217 on reasoning tasks.",
    },
    {
        "pdf": "DeepSeek_R1.pdf",
        "expected_page": 1,
        "question": "Which distilled models did the DeepSeek-R1 paper release?",
        "reference": "Alongside DeepSeek-R1-Zero and DeepSeek-R1, the authors open-sourced six dense models distilled from DeepSeek-R1, at 1.5B, 7B, 8B, 14B, 32B and 70B parameters, based on the Qwen and Llama model families.",
    },

    # --- DeepSeek-V4 ---
    {
        "pdf": "DeepSeek_V4.pdf",
        "expected_page": 1,
        "question": "Which two models make up the DeepSeek-V4 series, and what are their parameter counts and context length?",
        "reference": "The DeepSeek-V4 preview series contains two Mixture-of-Experts language models: DeepSeek-V4-Pro with 1.6T total parameters of which 49B are activated, and DeepSeek-V4-Flash with 284B total parameters of which 13B are activated. Both support a context length of one million tokens. DeepSeek-V4-Pro-Max is the maximum reasoning effort mode of DeepSeek-V4-Pro.",
    },
    {
        "pdf": "DeepSeek_V4.pdf",
        "expected_page": 1,
        "question": "What key architectural and optimization upgrades does DeepSeek-V4 introduce?",
        "reference": "DeepSeek-V4 introduces three key upgrades: a hybrid attention architecture combining Compressed Sparse Attention (CSA) and Heavily Compressed Attention (HCA) to improve long-context efficiency; Manifold-Constrained Hyper-Connections (mHC), which enhance conventional residual connections; and the Muon optimizer for faster convergence and greater training stability. Both models were pre-trained on more than 32T diverse, high-quality tokens followed by a comprehensive post-training pipeline.",
    },
    {
        "pdf": "DeepSeek_V4.pdf",
        "expected_page": 1,
        "question": "How efficient is DeepSeek-V4-Pro at one-million-token context compared with DeepSeek-V3.2?",
        "reference": "In the one-million-token context setting, DeepSeek-V4-Pro requires only 27% of the single-token inference FLOPs and 10% of the KV cache compared with DeepSeek-V3.2. This efficiency lets the authors routinely support one-million-token contexts, making long-horizon tasks and further test-time scaling more feasible.",
    },

    # --- Conditional Memory / Engram ---
    {
        "pdf": "Conditional Memory via Scalable Lookup, A New Axis of Sparsity for Large Language Models.pdf",
        "expected_page": 1,
        "question": "What is Engram and what gap in Transformers is conditional memory meant to fill?",
        "reference": "Mixture-of-Experts scales model capacity via conditional computation, but Transformers have no native primitive for knowledge lookup and are forced to simulate retrieval inefficiently through computation. The paper introduces conditional memory as a complementary axis of sparsity, instantiated as Engram: a module that modernises the classic N-gram embedding to give O(1) lookup. Conditional memory is proposed as a modelling primitive that sits alongside, rather than replaces, MoE's conditional computation.",
    },
    {
        "pdf": "Conditional Memory via Scalable Lookup, A New Axis of Sparsity for Large Language Models.pdf",
        "expected_page": 1,
        "question": "What is the Sparsity Allocation problem and what scaling law does it reveal?",
        "reference": "The Sparsity Allocation problem asks how to divide a budget between neural computation (MoE) and static memory (Engram). Formulating it reveals a U-shaped scaling law that identifies the optimal trade-off between the two. Guided by this law, the authors scale Engram to 27B parameters and show it beats a strictly iso-parameter and iso-FLOPs MoE baseline.",
    },
    {
        "pdf": "Conditional Memory via Scalable Lookup, A New Axis of Sparsity for Large Language Models.pdf",
        "expected_page": 1,
        "question": "What gains does Engram deliver, and what do the mechanistic analyses attribute them to?",
        "reference": "Engram was expected mainly to help knowledge retrieval, and it does improve MMLU by 3.4 and CMMLU by 4.0. However the larger gains appear in general reasoning, with BBH up 5.0 and ARC-Challenge up 3.7, and in code and math, with HumanEval up 3.0 and MATH up 2.4. Mechanistic analyses attribute this to Engram relieving the backbone's early layers from static reconstruction, which effectively deepens the network for complex reasoning, and to delegating local dependencies to lookups, which frees attention capacity for global context and lifts Multi-Query NIAH long-context retrieval from 84.2 to 97.0. Its deterministic addressing also allows runtime prefetching from host memory with negligible overhead.",
    },

    # --- Dense Passage Retrieval ---
    {
        "pdf": "Dense Passage Retrieval for Open-Domain Question Answering (2020).pdf",
        "expected_page": 1,
        "question": "By how much does DPR outperform BM25 on passage retrieval, and what does that mean for end-to-end QA?",
        "reference": "DPR outperforms a strong Lucene-BM25 system by 9% to 19% absolute in top-20 passage retrieval accuracy across a range of open-domain QA datasets. This retrieval improvement helps the end-to-end QA system establish new state-of-the-art results on multiple open-domain QA benchmarks, showing that retrieval can be implemented with dense representations alone rather than sparse term matching.",
    },
    {
        "pdf": "Dense Passage Retrieval for Open-Domain Question Answering (2020).pdf",
        "expected_page": 3,
        "question": "How is DPR's dual-encoder trained, and what role do in-batch negatives play?",
        "reference": "DPR trains a simple dual-encoder in which a question encoder and a passage encoder are learned so that the dot product of a question and its relevant passage is higher than for irrelevant passages. The best model uses gold passages from the same mini-batch as negatives plus one BM25 hard negative. With in-batch negatives, for a mini-batch of B questions and their B relevant passages the similarity matrix S = QP^T is B by B, so the model effectively trains on B-squared question-passage pairs while reusing computation, which makes training both efficient and more effective.",
    },
    {
        "pdf": "Dense Passage Retrieval for Open-Domain Question Answering (2020).pdf",
        "expected_page": 5,
        "question": "How many training examples does DPR need before it beats BM25?",
        "reference": "DPR trained with only 1,000 examples already outperforms BM25 in top-k retrieval accuracy on the Natural Questions development set. This shows that the dense retriever's embeddings can be learned from a small number of question-passage pairs rather than requiring massive supervision.",
    },
]


FIELDNAMES = ["id", "question", "reference", "pdf", "expected_page"]


def build_rows():
    rows = []
    for i, item in enumerate(QUESTIONS, start=1):
        rows.append({
            "id": f"q-{i:03d}",
            "question": item["question"],
            "reference": item["reference"],
            "pdf": item["pdf"],
            "expected_page": item["expected_page"],
        })
    return rows


def main():
    OUT.parent.mkdir(exist_ok=True)
    rows = build_rows()
    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} questions to {OUT}")


if __name__ == "__main__":
    main()
