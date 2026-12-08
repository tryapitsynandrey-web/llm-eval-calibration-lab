# Data card: HelpSteer2 annotator ratings

- **Source:** `nvidia/HelpSteer2` on Hugging Face, revision `990b2711a36180dd19d9c94b8627844866f8982a`, file `disagreements/disagreements.jsonl.gz`.
- **Paper:** Wang et al. (2024), "HelpSteer2: Open-source dataset for training top-performing reward models".
- **Licence:** CC BY 4.0.
- **Content:** individual annotator ratings for 23,652 prompt–response pairs. The dataset authors describe them as the ratings used to compute the mean scores in the main split.
  - Attributes: helpfulness, correctness, coherence, complexity, verbosity.
  - Scale: 0–4 Likert.
  - 2 to 6 ratings per response and attribute, most often 3. Some have only 2, because annotations were marked not ratable.
- **Columns used:** the five rating lists. Prompt and response text are not used.
- **Known properties:**
  - Annotators are not identified, so position in a list is not a stable rater id.
  - The responses come from the dataset authors' in-house models, not from proprietary providers.
- **Personal data:** none in the columns used.
