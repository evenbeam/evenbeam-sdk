# Changelog

## 1.1.0

### Added
- The use of each model of a lab request, in the header `X-Evenbeam-Models`.
- `observability/usage.py`: how many model calls and tokens a request of a lab used. The answer has them in its headers.
- `observability/failures.py`: one sentence for a person in place of the text of an exception.
- The one-sided upper confidence bound of a percentile (Conover 1999), and the sample size that it needs.

### Changed
- The paired interval has the continuity correction of method 10 (Newcombe 1998). A test compares it with a published example.
- The comparison with the baseline uses a one-sided error level of 2.5%, like the rates (before: 5%). Two perfect versions need 73 questions (before: 52).
- A rate check has three results: PASS, FAIL and NOT_ENOUGH_DATA with `n_needed`.
- `contains` and `label_set` read whole words and refuse an answer that names two results. An empty expected answer is an error of the question.
- A regular expression has a time limit (new dependency `regex`).

### Fixed
- The judge of faithfulness and relevance reads what 1.0 and 0.0 mean, and works without randomness. A small model gave wrong answers a good score.
- Two calls that create the same Chroma collection at the same moment both get it.

### Security
- Judge prompts mark every text from outside as data, and no text can leave its marks. `python -m evenbeam_sdk.eval.attack_check <model>` shows if a judge follows instructions in an answer.
- `evenbeam_sdk.limits`: the largest texts and lists that a lab takes.
- The access log has the path of a request and not its query.
- Current packages: `mlflow-skinny` 3.19 (the client alone) and `langchain-core` 1.x. `langchain`, `langgraph`, `pandas`, `pyarrow` and `tqdm` are out: nothing used them.
- The text of prompts and answers does not go to MLflow, which has no sign-in. `MLFLOW_LOG_TEXT=true` turns it on.


## 1.0.0 (2026-12-22)

### Changed
- Renamed to Evenbeam: the repository is `evenbeam-sdk` (was `llmops-common`), the package is `evenbeam_sdk` (was `llmops_common`). The default MLflow experiment is `evenbeam_labs`.
- README: the current modules, in plain technical English.

## 0.1.0 (Stage 1: one person, one agent)

### Added
- `stats/paired.py`: the Newcombe interval of a paired difference of rates.
- `LLMEvaluator.usage`: calls, time and tokens of the judge.

### Changed
- `non_inferiority` takes a margin. FAIL when the observed difference is the margin or worse; NOT_ENOUGH_DATA with `n_needed` when the interval is too wide.
