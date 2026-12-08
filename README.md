# LLM-as-a-judge calibration: how far can you trust an LLM judge?

[![CI](https://github.com/tryapitsynandrey-web/llm-eval-calibration-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/tryapitsynandrey-web/llm-eval-calibration-lab/actions/workflows/ci.yml)

**EvalLens** checks an LLM judge against human experts, on public data, with chance-corrected agreement and confidence intervals.

Teams increasingly let a model grade model outputs. This repo asks the question you should ask before you do that: does the judge agree with people, and compared with what? It uses the GPT-4 verdicts that LMSYS published with MT-Bench, the human expert verdicts on the same answer pairs, and the individual annotator ratings released with HelpSteer2. No API key is needed; every number is rebuilt from pinned files.

**Live report:** https://tryapitsynandrey-web.github.io/llm-eval-calibration-lab/

![Report: KPI tiles, the decision paragraph and the judge-versus-expert confusion matrix](docs/img/report.png)

## Results

<!-- results:start -->
| Measure | Value | 95% CI | n |
|---|---|---|---|
| Judge–expert κ (GPT-4 vs MT-Bench experts) | 0.48 | 0.45–0.51 | 3,355 verdicts |
| Expert–expert κ (reference) | 0.47 | 0.43–0.51 | 2,367 expert pairs |
| Raw agreement, judge–expert | 66.2% | 64.2%–68.2% | 3,355 |
| Raw agreement, expert–expert | 65.5% | 62.6%–68.5% | 2,367 |
| Raw agreement, judge–expert, ties excluded | 85.6% | 83.9%–87.4% | 2,129 |
| Judge verdict changed when answer order was swapped | 15.8% | 14.4%–17.3% | 2,400 pairs |
| HelpSteer2 annotator α, coherence | 0.20 | 0.19–0.21 | 23,652 responses |
| HelpSteer2 annotator α, complexity | 0.30 | 0.29–0.31 | 23,652 responses |
| HelpSteer2 annotator α, correctness | 0.47 | 0.46–0.48 | 23,652 responses |
| HelpSteer2 annotator α, helpfulness | 0.46 | 0.45–0.47 | 23,652 responses |
| HelpSteer2 annotator α, verbosity | 0.43 | 0.42–0.44 | 23,652 responses |

Generated from `artefacts/summary.json` (seed 0, 2,000 bootstrap draws over items).
<!-- results:end -->

## What the numbers support

The judge agrees with a human expert about as often as a second expert does: κ 0.48 against 0.47, with overlapping intervals. That sounds like good news until you look at the level. Both are moderate, so a single pairwise vote is a noisy label whether a person or the model casts it. With ties excluded, judge and expert agree on 86% of pairs, so most of the disagreement is about whether a pair is a tie. The judge also flipped its verdict on about one pair in six when the answers were shown in the other order.

So, for this data: the judge can stand in for one expert vote, but not for the review process. Run every pair in both orders and count a flip as a tie, aggregate several votes for labels that matter, and always report κ next to a human–human reference, never raw agreement alone. What κ is "good enough" depends on the task and on what a wrong label costs; the repo does not pretend to set that threshold.

One lesson from building it: the MT-Bench files store the same two models in either order. A naive join on `(model_a, model_b)` silently drops half of the expert verdicts. EvalLens puts every pair in one canonical order and flips the winner to match, and a test checks that all 3,355 expert verdicts are used.

## How it works

```mermaid
flowchart LR
    A[Hugging Face<br/>pinned revision] -->|sha256 check| B[data/cache]
    B --> C[MT-Bench: judge vs expert,<br/>expert vs expert, order swaps]
    B --> D[HelpSteer2: annotator α<br/>per attribute]
    C --> E[artefacts/summary.json<br/>pydantic-validated]
    D --> E
    E --> F[site/index.html<br/>static report]
    E --> G[README results table]
```

- `evallens fetch` downloads three files at fixed revisions and refuses any file whose sha256 differs.
- `evallens run` puts every pair in one model order, then computes the metrics. Cohen's κ for the judge against each expert; the same κ for every pair of *different* experts on the same item (a reference, not a ceiling); the share of "tie (inconsistent)" verdicts, which LMSYS recorded when the judge disagreed with itself after the answer order was swapped; Krippendorff's α (interval) for HelpSteer2 annotators.
- Every interval is a percentile bootstrap that resamples **items**, so several verdicts on one item stay together. The κ and α code is tested against textbook and published examples (Krippendorff 2011: α = 0.743 / 0.815 / 0.849), and a simulation checks that the κ interval covers the true value about 95% of the time.
- `evallens report` renders one self-contained HTML page; `evallens readme` rewrites the table above. Nothing is typed by hand.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and Python 3.12–3.14.

```bash
uv sync --locked
make demo          # fetch, run, report -> site/index.html
make test          # unit and property tests, offline
make test-data     # checks against the published MT-Bench figures (needs make demo first)
make lint          # ruff + pyright strict
uv run evallens readme   # refresh the results table from artefacts/summary.json
```

## Limitations and failure modes

- The judge verdicts are GPT-4 from 2023, produced by LMSYS. This repo calls no model, so it says nothing about current judges.
- MT-Bench covers 80 questions and six models; results may not transfer to other tasks, languages or answer styles.
- "Tie (inconsistent)" is counted as a tie, as in the MT-Bench paper. Treating it as a separate class would change κ.
- Expert–expert agreement uses only the items that two or more different experts rated, which may not be a random subset.
- HelpSteer2 annotators are anonymous, so α treats them as interchangeable and cannot tell a harsh rater from a hard item.
- Low α on HelpSteer2 means the human reference labels are themselves noisy; a judge measured against them inherits that noise.

## Data and licences

| Dataset | Use here | Licence |
|---|---|---|
| [lmsys/mt_bench_human_judgments](https://huggingface.co/datasets/lmsys/mt_bench_human_judgments) | judge and expert pairwise verdicts | CC BY 4.0 |
| [nvidia/HelpSteer2](https://huggingface.co/datasets/nvidia/HelpSteer2) (`disagreements/`) | individual annotator ratings | CC BY 4.0 |

Raw data is downloaded at run time and not stored in this repository. Data cards: [`docs/data-cards/`](docs/data-cards/). Design decisions: [`docs/decisions/`](docs/decisions/).

Code: MIT.
