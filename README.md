# VeriFraud-RBI

An LLM-assisted fraud investigation prototype that drafts case reports grounded in the Reserve Bank of India (RBI) fraud directions, then checks the claims in each report before a human reads it.

> Academic project. It uses synthetic PaySim data and is not a production or regulatory filing system.

## How it works

```
Transaction → Detect → Mask account IDs → Retrieve RBI provisions → Draft report → Verify claims
```

| Stage | What it does | Built with |
|---|---|---|
| Detection | Flags accounts drained to zero (or `isFlaggedFraud`) | Python rules |
| Privacy | Replaces account IDs with SHA-256 based aliases | `hashlib` |
| Retrieval | Finds the top 5 RBI provisions for the fraud category | ChromaDB, `all-MiniLM-L6-v2` |
| Investigation | Drafts a structured case report | Gemini (`gemini-3.5-flash-lite`) |
| Verification | Labels each claim Supported, Unsupported or Uncertain | Gemini, plus a rule check on paragraph numbers |

Unsupported claims are given a failure type: *Contradicted by Evidence*, *Evidence Not Found*, *Near-Miss/Conflated* or *Citation Misapplied*.

The web dashboard (React, TypeScript, Vite) shows the transaction queue, per-case investigation, an error injection lab and experiment results.

## Project structure

```
├── backend/
│   ├── agents/         detection, retrieval, investigation, verification
│   ├── data/           transactions, RBI text and chunks, indexing scripts
│   ├── experiments/    error injection experiment and saved results
│   ├── tests/          unit tests and manual scripts
│   ├── utils/          account ID masking
│   ├── api.py          FastAPI server
│   └── pipeline.py     end-to-end orchestration
├── frontend/           React dashboard
├── requirements.txt
└── test.py             end-to-end demo script
```

## Setup

Requirements: Python 3.11+, Node.js 20.19+ or 22.12+, and a [Gemini API key](https://aistudio.google.com/apikey).

Run these commands from the project root.

### 1. Backend

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```
GEMINI_API_KEY=your_key_here
```

Build the vector index (needed once; downloads the embedding model):

```bash
python backend/data/build_rbi_collection.py
```

Start the API:

```bash
uvicorn backend.api:app --reload
```

The API runs at `http://localhost:8000`, with interactive docs at `/docs`.

### 2. Frontend

In a second terminal:

```bash
cd frontend
npm ci
npm run dev
```

Open `http://localhost:5173`. To use a different API address, set `VITE_API_URL` (it includes `/api`).

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Server, API key and index status |
| GET | `/api/transactions?page=1&size=20` | Masked transactions with detection result |
| POST | `/api/analyze/{id}` | Run the full pipeline on one transaction |
| POST | `/api/lab/inject` | Compare a clean and a corrupted report (saved cases) |
| GET | `/api/experiment/results` | Saved experiment results |
| GET | `/api/reports` | Saved investigation reports |

## Data

- **Transactions:** a sample of 180 rows (90 fraud, 90 non-fraud) from [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1), a synthetic mobile money simulator.
- **Regulation:** RBI (Commercial Banks – Fraud Risk Management) Directions, 2026, RBI/DoS/2026-27/412, dated 31 July 2026, split into 11 chunks.

To regenerate the chunks, run `python backend/data/chunk_rbi_text.py`. To re-extract the text, first place the PDF at `backend/data/raw/rbi_fraud_directions_2026.pdf` and run `python backend/data/extract_rbi_pdf.py`.

## Results

### Detection (180 transactions)

| TP | FP | TN | FN | Precision | Recall |
|---|---|---|---|---|---|
| 88 | 25 | 65 | 2 | 0.78 | 0.98 |

### Verification (20 cases, one saved run)

| Injected error | Caught |
|---|---|
| Wrong amount | 20 / 20 |
| Fake account relationship | 20 / 20 |
| Non-existent paragraph citation | 20 / 20 |

None of the 147 claims in the clean reports was marked Unsupported.

Read these numbers with care. The sample is small and synthetic, the injected errors are easy to spot (`+10,000`, `ACC_FAKE1234`, `Para 999`), and the same model drafts and verifies. They do not show how the verifier performs on subtle errors.

## Tests

```bash
python -m backend.tests.test_detection_evaluation   # no API key needed
python -m unittest backend.tests.test_error_injection
python test.py                                      # needs API key and index
```

To rerun the verification experiment (uses API quota and overwrites `results.json`):

```bash
python -m backend.experiments.error_injection
```

## Limitations and future work

- Retrieval is English only. Hindi support is planned.
- There is no check yet for whether a cited provision has been superseded.
- The dashboard has no approve, edit or reject step yet.
- Detection is rule-based. A trained classifier is a possible next step.
- One unit test (`test_experiment_records_verifier_omission_as_a_miss`) currently fails.

## Team

Department of Information Technology, VPKBIET, Baramati (2026-27)

- Vaishnavi Sapkal
- Sayali Ghorpade
- Mrunal Kale
- Vaibhavi Gaikwad

**Guide:** Mr. Pradeep Patil
