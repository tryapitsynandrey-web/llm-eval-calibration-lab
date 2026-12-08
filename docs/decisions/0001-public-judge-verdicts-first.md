# 0001 — Start from published judge verdicts, not live model calls

**Context.** A judge-calibration report needs judge outputs. Calling a model needs an API key and money. Its result also drifts as providers update models, so nobody could reproduce the numbers later.

**Decision.** v1 uses the GPT-4 verdicts that LMSYS published with MT-Bench. In that data the same answer pairs also carry expert verdicts. LMSYS also recorded which verdicts flipped when the answer order was swapped.

**Consequences.**
- Anyone can rebuild every number from three pinned files, without a key.
- The results describe one 2023 judge, not current models; the report says so.
- Calling a live judge (rubric scoring, verbosity probes, test–retest) needs a cached-output design and comes later.
