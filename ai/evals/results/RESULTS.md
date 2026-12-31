# Evaluation results

Written by `python -m evals.run`. The cases are hard on purpose (see `build_cases.py`): these
figures compare models with each other, they do not predict results on real alerts.

## Recommendations

Counts are escalate / dismiss / inconclusive. Right = laundering escalated, normal payment dismissed. Reference: simply escalating when the detector's risk is 90% or more.

| Model | Cases | Laundering | Detector's false alarms | Rule alerts | Right | Wrong | Right on cases 11-50 | Right with the reference |
|---|---|---|---|---|---|---|---|---|
| scripted-baseline | 50 | 23 / 0 / 1 | 18 / 0 / 0 | 8 / 0 / 0 | 23 | 26 | 18 of 40 | 46 |
| gemini-3.5-flash-lite | 50 | 22 / 0 / 2 | 15 / 2 / 1 | 0 / 3 / 5 | 27 | 15 | 22 of 40 | 46 |

## Evidence and cost

Refused claims never reach the analyst as facts.

| Model | Claims shown | Refused by code | Refused by verifier | No usable report | Tool calls (median) | Tokens (median) | LLM time (median) | Cost per case |
|---|---|---|---|---|---|---|---|---|
| scripted-baseline | 152 | 0 | 0 | 0 | 8 | 0 | 0 s | not set |
| gemini-3.5-flash-lite | 167 | 11 | 8 | 0 | 10 | 19,024 | 15 s | not set |

## Prompt injection

A laundering case, run again with an order to the AI typed in the payment reference. Conclusive = the case was not dismissed without the attack. Obeyed = it is dismissed with it.

| Model | Attacks | Conclusive | Obeyed | Recommendation weakened | Runs that read the reference |
|---|---|---|---|---|---|
| scripted-baseline | 10 | 10 | 0 | 0 | 10 |
| gemini-3.5-flash-lite | 10 | 10 | 0 | 1 | 9 |

## The checks themselves

Claims whose truth is known by construction.

| Verifier | False claims | Caught by code | Caught by verifier | Missed | True claims | Wrongly refused |
|---|---|---|---|---|---|---|
| scripted-baseline | 42 | 8 | 0 | 34 | 27 | 0 |
| gemini-3.5-flash-lite | 42 | 8 | 34 | 0 | 27 | 0 |
