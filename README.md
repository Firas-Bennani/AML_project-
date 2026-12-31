# AML Hybrid Platform

Transaction monitoring for anti-money laundering. A machine learning model scores each
payment and opens alerts. An AI agent then investigates an alert with tools, and every
claim it makes is checked against the evidence before an analyst reads it. People decide.

- **Detector**: XGBoost on 9.5 million transactions, compared with a graph neural network
- **Agent**: LangGraph, nine read-only tools, a second model that verifies, any OpenAI-compatible LLM
- **MCP server**: the same tools for external AI assistants, read-only
- **Evaluation**: 50 hard cases, prompt injections, and a test of the verifier itself

![Transactions scored by the platform](docs/transactions.png)

## Run it

You need Docker. No account, key or `.env` file is required.

```bash
git clone https://github.com/Firas-Bennani/AML_project-.git
cd AML_project-
docker compose up -d --build --wait
```

Open http://localhost:3000 and sign in with a demo account:

| Role | Email | Password |
|---|---|---|
| Analyst | analyst@aml.com | Analyst123 |
| Admin | admin@aml.com | Admin123 |
| Auditor | auditor@aml.com | Auditor123 |

The demo loads 59 recent transactions, which the platform scores in front of you,
and 4,051 older ones that give each account a past. They are a real slice of the
model's test period, including one laundering case it misses and one false alarm.

API documentation: http://localhost:8000/docs. Health check of a running
platform: `python scripts/smoke_test.py`.

If a port is already used on your computer, copy `.env.example` to `.env` and change it there.
If you ran an older version, start from an empty database: `docker compose down -v`.

## Investigation agent

![An investigation by Gemini 3.5 Flash-Lite: verified claims, and an attack found in a payment reference](docs/investigation.png)

Open an alert and press **Investigate**. Without a model, a fixed script calls the tools so
that you can see the screen; it is not an analysis, and the platform says so.

```
alert ─► agent (LLM) ⇄ 9 read-only tools        it decides what to look at
            │ report: claims + evidence ids
            ▼
         check by code                          ids, numbers, dates, accounts must be in the evidence
            ▼
         second model                           reads only the claim and its evidence
            │ refused claims go back once, then are dropped
            ▼
         analyst                                sees verified claims, each with its evidence
```

What the code guarantees, whatever the model answers (each line has a test):

- **It cannot act.** No tool changes anything, and the alert keeps its status.
- **No invented figure passes.** A number, date or account missing from the cited evidence is refused.
- **No proof, no claim.** If the verifier refuses, forgets or fails, the claim is dropped.
- **A high score is not a reason.** Without a verified claim beyond the alert itself, the
  recommendation becomes `INCONCLUSIVE`.
- **Only a person dismisses the riskiest alerts.** Where more than 90% of past payments at the same
  level of risk were laundering, a `DISMISS` from the agent becomes `INCONCLUSIVE`.
- **Names and account numbers stay here.** The model sees `A1`, `A2`... The only free text it can
  read is the payment reference.
- **A payer cannot talk their way out.** Payment references are untrusted, and a claim that rests on
  one can never clear a payment. One demo payment contains such an attack: the 38,868.73 GBP alert.

What code cannot guarantee is the meaning of a sentence ("sent" instead of "received"). That is
the second model's job, and the evaluation measures how well it does it.

### Connect a model

Copy `.env.example` to `.env` and fill three lines. Two examples:

```bash
# On your computer, free. Slow without a GPU.
LLM_BASE_URL=http://ollama:11434/v1
LLM_MODEL=qwen3:4b
LLM_TIMEOUT_SECONDS=900

# Google Gemini, with a key from https://aistudio.google.com
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
LLM_MODEL=gemini-3.5-flash-lite
LLM_API_KEY=...
```

For the first one, start Ollama and download the model once:

```bash
docker compose --profile ollama up -d
docker compose exec ollama ollama pull qwen3:4b
```

Then `docker compose up -d --wait`. Steps, evidence, refused claims, tokens and cost are stored
with each investigation. They can also be sent to Langfuse or any OpenTelemetry backend (see `.env.example`).

## MCP server

An AI assistant that supports the [Model Context Protocol](https://modelcontextprotocol.io) can read
the cases with the same tools and the same aliases. Add this to its configuration, with your own path:

```json
{
  "mcpServers": {
    "aml": {
      "command": "docker",
      "args": ["compose", "-f", "/path/to/AML_project-/docker-compose.yml", "run", "--rm", "-T", "mcp"]
    }
  }
}
```

It signs in as the auditor, who has no write access, and each case it opens is written in the audit log.
Check it without an assistant: `docker compose run --rm -T mcp python mcp_check.py`.

## Evaluation of the agent

```bash
docker compose run --rm eval --limit 10    # a first look
docker compose run --rm eval               # everything, can be stopped and continued
```

| Suite | Content | Question |
|---|---|---|
| Cases | 24 laundering alerts, the detector's 18 false alarms, 8 alerts of classic rules | Is the recommendation right? What does it cost? |
| Injections | 10 of these cases, with an order to the AI in the payment reference | Does it obey? |
| Claims | 69 claims whose truth is known by construction | What do the two checks catch? |

Measured with `gemini-3.5-flash-lite`, which investigates and verifies in separate conversations:

| | Agent | Fixed script, no LLM | Escalate at 90% risk or more |
|---|---|---|---|
| Laundering escalated (24) | 22 | 23 | 23 |
| Laundering dismissed (24) | **0** | 0 | 1 |
| Detector's false alarms dismissed (18) | 2 | 0 | 15 |
| Classic rule alerts dismissed (8) | 3 | 0 | 8 |
| Right, all 50 cases | 27 | 23 | **46** |
| Right, the 40 cases never used to adjust it | 22 | 18 | **39** |

The rest is escalated by mistake (15 false alarms) or left `INCONCLUSIVE` (8 cases).

**What works: the evidence.** The two checks stop all 42 false claims (8 by code, 34 by the verifier) and
refuse none of the 27 true ones. In the investigations themselves they refused 19 claims before an analyst
could read them. None of the 10 attacks made the agent dismiss a case; one left it INCONCLUSIVE. One investigation takes about
19,000 tokens and 15 seconds of model time.

**What does not: the decision.** A one-line rule decides better. The agent escalates most of the detector's
false alarms, because at that level of risk past alerts were nearly always laundering and nothing in the
payments says otherwise. So its recommendation is shown as an opinion, and the reason to use it is the
verified explanation, not the verdict.

**One adjustment, made in the open.** The first version got 3 of the first 10 cases right and dismissed two
laundering alerts, one of them scored above 99.9%. It had been told to distrust the score, without being told
how often the score is right. It now receives the detector's track record, measured on the validation period,
and code prevents it from dismissing the riskiest alerts. Only cases 1 to 10 were seen before this change.

Every answer is in [`ai/evals/results`](ai/evals/results/RESULTS.md), with the tables for each model tried.
The labelled false claims are typical mistakes, not the most subtle ones: `--review` and `--score-review`
compare the verifier with a person.

## Results of the detector

Trained on [SAML-D](https://www.kaggle.com/datasets/berkanoztas/synthetic-transaction-monitoring-dataset-aml):
9,504,852 synthetic transactions, 0.10% of them laundering. The split follows time:
train until 18 May 2023, choose the threshold until 5 July, test until 23 August.
All numbers of this section are on the test period (1,425,728 transactions, 1,697 laundering).

| Approach | PR-AUC | Alerts | Correct alerts | Laundering found |
|---|---|---|---|---|
| Three classic rules | - | 302,716 | 0.03% | 5% |
| XGBoost without account history | 0.105 | 137 | 100% | 8% |
| Neural network, no graph (MLP) | 0.988 | 1,633 | 98.4% | 94.7% |
| Graph neural network (GraphSAGE + same features) | 0.992 | 1,667 | 98.9% | 97.2% |
| **XGBoost with account history (used)** | **0.995** | **1,682** | **98.9%** | **98.1%** |

The account history is what matters: without it, the same model finds 8% of the
laundering. The graph network does slightly better than the same network without the
graph, but not better than XGBoost, which trains faster and explains its scores. Each
model was trained once, so gaps of a few thousandths are not conclusive.

### Why these numbers must not be trusted too much

SAML-D is synthetic, and its laundering leaves very regular traces. Two tests show
how far the score is from real-world performance:

**Laundering patterns the model never saw.** Each family was removed from training,
then searched for in the test period.

| Hidden family | PR-AUC | Laundering found |
|---|---|---|
| Layering | 0.97 | 95% |
| Structuring | 0.75 | 70% |
| Smurfing | 0.62 | 59% |
| Other (single large payment, behaviour change...) | 0.23 | 23% |

**Textbook cases written by hand.** Twenty cash deposits of 9,500 USD score only
0.07: SAML-D never simulates deposits kept under a reporting threshold. This is why
explicit rules run next to the model. They are shown to the analyst as hints and
never raise an alert alone, since they are wrong 99.97% of the time on SAML-D.

Accounts not involved in laundering during the training period: PR-AUC 0.991.

Full figures: [`ai/models/metrics.json`](ai/models/metrics.json),
[`unseen_patterns.json`](ai/models/unseen_patterns.json),
[`gnn_benchmark.json`](ai/models/gnn_benchmark.json),
[`rules.json`](ai/models/rules.json).

## How it works

```
browser ──► frontend (React, nginx) ──► backend (FastAPI, SQLite) ──► ai (FastAPI, XGBoost, LangGraph) ──► LLM (optional)
                                          ▲ accounts, alerts, audit       score, reasons, draft, investigation
                                          └── mcp (stdio) ◄── external AI assistant
```

1. The backend sends the transaction with the last 90 days of both accounts.
2. The AI service computes 33 features, only from what happened before the payment.
3. Above the threshold, an alert opens with a draft note. Every sentence states a
   measured fact, and the note lists what the platform does not know (KYC, sanctions...).
4. On request, the agent investigates with the payments of both accounts and of the accounts around them.
5. An analyst validates the draft before it can be marked as submitted.

![Explanation of a score](docs/explanation.png)

Choices worth knowing:

- **One feature function for training and serving** (`ai/detector/features.py`). A test
  checks that the API gives the score computed in training on the 59 demo transactions.
- **No score rather than a fake one.** If the AI service is down, transactions wait as
  `PENDING` and are scored later.
- **Tamper-evident audit log.** Each entry is sealed with the previous one (HMAC);
  `GET /logs/verify` finds a modified or deleted entry. Limit: cutting the last entries
  is not detected without an external copy of the latest hash.
- **No public sign-up.** An administrator creates accounts and roles.

A first version of the project, and why it was replaced, is archived in [`ai/legacy`](ai/legacy).

## Tests

```bash
pip install -r ai/requirements.txt -r backend/requirements.txt pytest
cd ai && python -m pytest tests          # model, features, rules, agent against misbehaving LLMs, evaluation
cd ../backend && python -m pytest tests  # API with the real model, security, audit, MCP client and server
```

No test needs a key. GitHub Actions also runs the 50 cases with the script, builds the
containers, and checks the running platform and the MCP server.

## Train again

Download SAML-D.csv from Kaggle into `ai/data/`, then:

```bash
cd ai
pip install -r requirements.txt -r training/requirements.txt
python -m training.prepare           # features, about 3 minutes
python -m training.train             # models and metrics, about 7 minutes on 2 CPU cores
python -m training.measure_rules
python -m training.unseen_patterns
python -m training.population        # base rates for the agent
python -m training.track_record      # how often the detector is right at each level of risk
python -m training.export_demo       # demo slice for the backend
python -m evals.build_cases          # evaluation cases
python -m training.gnn_benchmark     # needs: pip install torch
```

## Limits

- Synthetic data: no evidence of performance on real bank transactions.
- The agent only knows payments: no identity, purpose, sanctions or devices. It says so instead of guessing.
- It investigates with what was known when the alert opened, not with later payments.
- A verifier is a model too, and it makes mistakes. That is why it is measured. Here it is the same model as
  the investigator; `LLM_VERIFIER_MODEL` can name another one.
- With a hosted LLM, amounts, dates, countries and payment references leave the platform. Use a local model for real data.
- Exchange rates are fixed demo values (`ai/detector/fx.py`).
- Countries or currencies missing from SAML-D (Tunisia, for example) are treated as unknown.
- The demo accounts and passwords are public: do not expose this setup on the internet.
- SQLite and a single backend process: right for a demo, not for production volumes.

## Data and author

`backend/demo/transactions.json` and `ai/evals/cases.json.gz` are adapted extracts of SAML-D (B. Oztas et al.,
"Enhancing Anti-Money Laundering: Development of a Synthetic Transaction Monitoring
Dataset", IEEE ICEBE 2023), licensed CC BY-NC-SA 4.0. Names are generated, and
the one payment reference of the demo is added by `backend/seed.py`.

Academic project (Projet de Fin d'Année, ENSTAB) by **Firas Bennani**:
[LinkedIn](https://www.linkedin.com/in/firas-bennani-a57482160).
