# VICHARA

VICHARA is a research prototype for explainable, precedent-grounded Indian legal judgment analysis. It provides a web interface for uploading or entering case text, processing it, viewing an outcome classification with supporting evidence and explanations, and revisiting prior analyses.

> **Not legal advice.** VICHARA is experimental decision-support software. Its outputs are not legal advice, a binding opinion, or a substitute for review by a qualified legal professional.

## Project status

The application and research code are usable for local development. The trained model checkpoint and legal corpus are **not included** in this repository. On a fresh clone, the app will report prediction as unavailable until a compatible checkpoint is trained or supplied; it does not fabricate predictions.

| Model / result | Official-test accuracy | Macro F1 |
|---|---:|---:|
| Original TF-IDF baseline | 63.55% | 0.6312 |
| Current sparse model (`cjpe_strong_best`) | 65.85% | 0.6558 |
| Paper-reported XLNet+BiGRU result | 77.78% | 0.7779 |

The sparse model improves on the original project baseline but does not reach the paper result. These are not controlled, apples-to-apples comparisons: training regimes and methods differ, and the shared official test set has appeared in prior experiments. The current model uses full judgments, which can include outcome language; these are retrospective classification results, not estimates of pre-judgment prediction.

## What is included

- React and TypeScript frontend with Dashboard, New Analysis, and Case History.
- FastAPI backend with document processing, case persistence, outcome prediction, evidence retrieval, explanations, and citation checks.
- SQLite for local development; PostgreSQL configuration through Docker Compose.
- Reproducible IL-TUR dataset audit, baseline training, validation-first model comparisons, error diagnostics, and an experimental XLNet+BiGRU pipeline.
- Automated backend tests and a production frontend build.

**Retrieval limitation:** no verified legal-source corpus is bundled. Retrieval currently uses available uploaded case material; precedent-grounding against a curated legal collection requires adding and validating an appropriate corpus.

## Run locally (Windows PowerShell)

Requirements: Python 3.11 or later, Node.js 20 or later, and npm.

From the project root:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
Copy-Item .env.example backend\.env
```

In the first terminal, start the API:

```powershell
Set-Location backend
python -m uvicorn app.main:app --reload --port 8000
```

In a second terminal, start the frontend:

```powershell
Set-Location frontend
npm ci
npm run dev -- --host 127.0.0.1
```

Open <http://localhost:5173>. Interactive API documentation is at <http://localhost:8000/docs>.

The backend reads `backend\.env` when launched from the `backend` directory. Review `.env.example` and use your own deployment settings outside local development. Never commit `.env` files, credentials, or production secrets.

### Docker Compose

`docker compose up --build` starts the local development services. The Compose database credentials are development-only examples; **do not use them in a public or production deployment**. Change credentials and apply appropriate security, access-control, and data-retention policies before exposing any service.

## Prediction checkpoint

Model checkpoints are intentionally excluded from Git. A fresh clone will therefore have no trained checkpoint until one is created locally. After confirming access to the IL-TUR CJPE dataset and its terms, run from the project root:

```powershell
python ml\scripts\train_cjpe_strong_experiment.py
```

This validation-first run writes `storage\checkpoints\prediction\cjpe_strong_best.joblib` and metrics to `storage\experiment_results\cjpe_strong_experiment.json`. The API is configured to use that model name by default. Keep generated checkpoints and any judgment data local; do not upload them unless you have the rights and authorization to do so.

To run the paper-architecture checks without training:

```powershell
python ml\scripts\train_cjpe_xlnet.py --smoke-test
```

Full XLNet+BiGRU training requires a CUDA-capable GPU and substantial compute. The local CPU-only environment has not run that benchmark. See [`docs/model_documentation.md`](docs/model_documentation.md) for experiments, splits, validation protocols, and known limitations.

For a step-by-step Colab/Kaggle GPU workflow, open [`notebooks/cjpe_xlnet_bigru_gpu_training.ipynb`](notebooks/cjpe_xlnet_bigru_gpu_training.ipynb) or [launch it directly in Colab](https://colab.research.google.com/github/ShaheemShaik26/Vichara/blob/main/notebooks/cjpe_xlnet_bigru_gpu_training.ipynb). The exported transformer checkpoint still needs a backend inference adapter before it can be used by the app.

## Tests

From the project root:

```powershell
Set-Location backend
python -m pytest -q
Set-Location ..\frontend
npm ci
npm run build
```

The backend tests run with pytest. The frontend currently has no unit-test files; use the TypeScript/Vite production build as its check.

## Data, privacy, and licensing

The project does not redistribute the IL-TUR dataset or trained checkpoints. Before downloading or using the dataset, review the dataset publisher's current terms and any applicable Hugging Face access requirements. Dataset and model terms are separate from the license for this application's source code.

Do not upload real case files, confidential legal material, personal information, local databases, access tokens, or credentials to a public repository. Treat case documents and generated analyses as potentially sensitive.

The project source code is licensed under the MIT License; see [`LICENSE`](LICENSE). This license does not grant rights to third-party datasets, model weights, or other materials.

## Documentation

- [Architecture](docs/architecture.md)
- [Installation notes](docs/installation.md)
- [Model experiments and limitations](docs/model_documentation.md)
- [Dataset documentation](docs/dataset_documentation.md)
- [Known limitations](docs/limitations.md)
