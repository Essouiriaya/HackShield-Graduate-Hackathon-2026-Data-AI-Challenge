
# HackShield – VeriClaim
### Graduate Hackathon 2026 | Data & AI Challenge

VeriClaim is a prototype AI-assisted insurance claim analysis system. It combines three specialized agents to process claim documents and extract information that can support insurance claim assessment.

## Project Overview

The prototype integrates three agents:

- **Image Agent:** Processes claim images and performs image-based analysis.
- **PDF Agent:** Extracts information from PDF documents.
- **Form Agent:** Processes structured claim form information.

An orchestrator coordinates the agents, collects their outputs, and produces a consolidated analysis.

## Architecture

```text
                 Insurance Claim
                        |
                        v
                  Orchestrator
                        |
          +-------------+-------------+
          |             |             |
          v             v             v
      Image Agent   PDF Agent    Form Agent
          |             |             |
          +-------------+-------------+
                        |
                        v
                 Evidence Store
                        |
                        v
             Consistency & Fraud Analysis
                        |
                        v
                Consolidated Result
                        |
                        v
                  JSON Output
```

## Technologies

- Python
- FastAPI
- React
- Vite
- PyTorch / Transformers
- ONNX Runtime
- Pydantic

## Running the Project

### 1. Backend

Open a terminal:

```powershell
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload
```

The API will be available at:

`http://127.0.0.1:8000`

API documentation:

`http://127.0.0.1:8000/docs`

### 2. Frontend

Open another terminal:

```powershell
cd frontend
npm install
npm run dev
```

The dashboard will be available at:

`http://localhost:5173`

## Demo Execution

To run the integrated workflow on the demo claim:

```powershell
cd backend
python -c "from app.main import orchestrator; import json; result = orchestrator.run_claim('CLM-DEMO-001'); print(json.dumps(result, indent=2, ensure_ascii=False, default=str))"
```

The generated workflow result is also provided in the repository:

`results.json`

## Current Implementation Status

### Implemented and tested

- Integration of the Image, PDF, and Form agents.
- Backend orchestration of the three agents.
- Evidence collection and structured storage.
- Consistency and heuristic fraud analysis.
- FastAPI endpoints for claim analysis.
- React dashboard for displaying analysis results.
- Successful execution of the demo claim.
- JSON export of the consolidated workflow result.

### Not yet completed

This repository contains a working prototype, not a complete implementation of all challenge requirements.

The following tasks remain:

- Processing and validating all four required synthetic test cases.
- Implementing the final standardized decision output (`example-decision.json`).
- Completing the required evidence citation validation.
- Evaluating the system against the challenge's expected results.
- Producing quantitative evaluation metrics.
- Measuring execution latency and processing costs.
- Completing degraded-input and perturbation tests.
- Further validating the agents on different claim scenarios.

## Important Notes

The provided `results.json` contains the actual output of the integrated demo workflow. It is not the final standardized insurance decision format required by the challenge.

Fraud scores and consistency results are prototype-level indicators and should not be interpreted as definitive insurance decisions or confirmed fraud probabilities. Human review remains necessary.

## Project Status

**Functional prototype – further development and challenge validation required.**
