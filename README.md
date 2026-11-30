# BankGuard

[![CI/CD](https://github.com/sap6011/bank-guard/actions/workflows/ci.yml/badge.svg)](https://github.com/sap6011/bank-guard/actions/workflows/ci.yml)

BankGuard detects money laundering in bank transfers. A classifier, chosen from eight model families under evaluation rules fixed in advance, runs behind a live API and web page. A LangGraph multi-agent investigation workflow with human review is in progress.

**Live demo: https://sap6011.github.io/bank-guard/**

The API scales to zero when idle, so the first load after a quiet spell takes up to about 30 seconds.

## Try it

- Browse 4,256 test transfers: all 956 laundering transfers from the test days, plus a sample of normal ones.
- Open one to see its risk rank, whether it raises an alert, its true label, and the past transfers that moved its score most.
- Run a what-if: change the amount or remove past transfers, then score it again.
- Read the model card: test results, recall by laundering group, alert thresholds and known blind spots.

## Results

The model is a small transformer, trained from scratch, that reads each transfer together with the recent transfers of its sender and receiver. The data is the synthetic IBM AML dataset (HI-Small), split by time. The test days, 9 and 10 September, hold 862,792 transfers, 956 of them laundering (0.11%, so a random ranking scores a PR-AUC of about 0.001).

| Model | Test PR-AUC | Recall at 0.1% FPR | Recall at 1% FPR |
|---|---|---|---|
| **Sequence transformer (chosen on validation)** | **0.339** | **45.6%** | **78.6%** |
| TabPFN-3.5-Fast, a tabular foundation model | 0.215 | 26.8% | 57.9% |
| Qwen3-0.6B fine-tuned with LoRA on rows written as text | 0.174 | 21.2% | 47.8% |
| ModernBERT fine-tuned on rows written as text | 0.145 | 19.8% | 54.6% |
| LightGBM on the same 22 features | 0.131 | 18.6% | 51.6% |
| DistilBERT fine-tuned on rows written as text | 0.056 | 9.3% | 34.6% |

The model was chosen on validation before any test score existed; the other five are shown for reference.

Known limits, also shown in the demo's model card:

- Laundering sent by hub accounts (110 of the 956 test cases) is missed by every model.
- The test days differ from validation, mainly through a wave of occasionally active accounts on 9 September. Alert thresholds set on validation, as in the demo, flag 3.7% of normal test transfers instead of the planned 1%.

Method, ablations and error analysis: [docs/MODELLING.md](docs/MODELLING.md).

## How it's built

| Part | Stack |
|---|---|
| Modelling | PyTorch, LightGBM, Hugging Face Transformers, MLflow; notebooks in `notebooks/` |
| Serving | FastAPI (`src/bankguard/api.py`). Served scores match the evaluated ones. Explanations come from removing one past transfer at a time and scoring again |
| Front end | React, TypeScript and Vite, hosted on GitHub Pages (`frontend/`) |
| Deployment | GitHub Actions runs ruff, pytest and the front end checks, then builds the Docker image, pushes it to Artifact Registry and deploys it to Cloud Run. Sign-in is keyless (Workload Identity Federation), and the model files come from the `model-v1` release, checked against their SHA-256 hashes |

## Status

Done: modelling, packaging, CI, the scoring service and page, and continuous deployment. Next: the LangGraph investigation workflow, its evaluation harness, and polish. Plan and scope: [BankGuard_PRD.md](BankGuard_PRD.md).

## Run locally

Requires [uv](https://docs.astral.sh/uv/), Node 24 and the [GitHub CLI](https://cli.github.com/).

```bash
uv sync
gh release download model-v1 --dir release
```

Move `preprocessing.json` and the three `sequence_seed*.pt` files into `models/sequence/`, and `bundle.npz` into `models/demo/`. Then, in two terminals:

```bash
uv run uvicorn bankguard.api:app        # API docs at http://127.0.0.1:8000/docs
cd frontend && npm ci && npm run dev    # page at http://localhost:5173
```

`uv run pytest` runs the tests; those that need the model files are skipped without them.

## Licence

The code and the trained model files are under the [MIT licence](LICENSE). The demo bundle contains IBM AML data and stays under CDLA-Sharing-1.0; see [DATA_NOTICE.md](DATA_NOTICE.md).