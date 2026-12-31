# First version (not used)

Kept to show where the project started. Nothing here is imported or deployed.

- `train.py`, `detection/`: account-level GraphSAGE. Every demo account scored
  between 0.61 and 0.69, so it flagged everybody (precision 0.8%).
- `investigation/`: LangGraph workflow, never called by the API. Its report template
  stated facts that nobody had measured. Replaced by `ai/investigator`, where a claim
  without evidence is dropped.
