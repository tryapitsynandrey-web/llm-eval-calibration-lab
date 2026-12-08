# Data card: MT-Bench human judgments

- **Source:** `lmsys/mt_bench_human_judgments` on Hugging Face, revision `f7d2896d2cc5d80f8b55c2bbc722613555233c25`.
- **Paper:** Zheng et al. (2023), "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena".
- **Licence:** CC BY 4.0.
- **Files used:**
  - `data/gpt4_pair-…parquet`: 2,400 GPT-4 pairwise verdicts;
  - `data/human-…parquet`: 3,355 expert verdicts.
- **Columns used:** `question_id`, `model_a`, `model_b`, `turn`, `judge`, `winner`. The conversation text is not used.
- **Verdict values:**
  - judge: `model_a`, `model_b`, `tie`, `tie (inconsistent)`. The last one means the verdict changed when the answer order was swapped;
  - experts: `model_a`, `model_b`, `tie`.
- **Known properties:**
  - 6 models, 80 questions with 2 turns each, 65 anonymous expert ids.
  - The two files store the same pair of models in different orders. For example, `claude-v1` is never `model_a` in the judge file but is `model_a` in 445 expert rows.
  - EvalLens orders each pair alphabetically and flips the winner to match before joining. Without that step, 1,604 of the 3,355 expert verdicts find no judge verdict.
- **Personal data:** none in the columns used.
