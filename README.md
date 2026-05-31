# PolicyBot — RAG + Agentic AI Document Assistant

A production-quality AI document assistant that answers questions about uploaded PDF policy documents using **Retrieval-Augmented Generation (RAG)** and an **agentic LangGraph workflow**. Built as a portfolio project demonstrating end-to-end LLM engineering across retrieval, reasoning, security, evaluation, and deployment.

---

## Demo

> Ask PolicyBot: *"What is the Commercial and Industrial Property Tax rate in Victoria?"*

```
Answer: The Commercial and Industrial Property Tax (CIPT) is set at a flat rate of 
1% of the property's unimproved land value per annum, with no tax-free threshold. 
The tax commences 10 years after the initial transaction date.

Sources: LPLC-A-Guide-to-Property-Taxes-in-Victoria-2026.pdf,
         Commercial-and-Industrial-Property-Tax-Reform-Information-Sheet.pdf
```

---

## Architecture

```
User (HTML/JS Frontend)
        │
        ▼
FastAPI Backend (/chat, /upload, /health)
        │
        ├── Security Layer
        │     ├── Prompt injection detector (regex patterns)
        │     ├── PII redaction filter (email, phone, ABN, TFN)
        │     └── Audit logger (JSON audit trail)
        │
        ├── LangGraph Agent
        │     ├── Node 1: Retrieve  → ChromaDB vector search (top-k chunks)
        │     ├── Node 2: Assess    → LLM relevance check
        │     ├── Node 3: Generate  → Grounded answer with source citation
        │     └── Node 4: Escalate → "Not found" response if irrelevant
        │
        └── Evaluation Module
              └── LLM-as-judge scoring (faithfulness, answer relevancy)
```

---

## Tech Stack

| Category | Tools |
|---|---|
| LLM | OpenAI GPT-4o-mini |
| Agent Framework | LangGraph |
| Vector Store | ChromaDB |
| Embeddings | OpenAI text-embedding-3-small |
| Backend | FastAPI, Pydantic, Python 3.11 |
| Frontend | Vanilla HTML/CSS/JavaScript |
| Evaluation | Custom LLM-as-judge (faithfulness, answer relevancy) |
| Security | Regex prompt injection detector, PII redaction, JSON audit logging |
| Deployment | Docker, docker-compose |
| Language | Python (primary), JavaScript (frontend) |

---

## Key Features

- **RAG Pipeline** — PDFs are chunked, embedded, and stored in ChromaDB. Queries retrieve the most semantically relevant chunks before generation.
- **Agentic Workflow** — LangGraph state machine decides whether to generate an answer or escalate to "not found" based on relevance assessment.
- **Source Attribution** — Every answer includes citations of the source documents used, supporting responsible AI principles.
- **AI Security** — Input guardrails detect prompt injection attempts and redact PII before logging.
- **Audit Logging** — Every request is logged with timestamp, sanitised query, and flag status for traceability.
- **LLM Evaluation** — Custom evaluation framework scores faithfulness and answer relevancy across a test dataset.
- **REST API** — FastAPI backend with typed Pydantic schemas and async-ready endpoints.
- **Containerised** — Docker + docker-compose for reproducible deployment.

---

## Evaluation Results

Evaluated across 5 Victorian property policy questions:

| Metric | Score |
|---|---|
| Faithfulness | 1.00 |
| Answer Relevancy | 0.95 |

**Faithfulness 1.0** confirms the system does not hallucinate — all answers are fully grounded in the retrieved source documents.

---

## Document Coverage

PolicyBot is pre-loaded with Victorian property and housing policy documents:

- Victoria Property Taxes Guide 2026 (LPLC)
- Commercial & Industrial Property Tax Reform Information Sheet
- Victoria's Housing Statement 2024–2034
- Navigating Victoria's Tax (Savills, June 2024)
- Rental Properties Guide 2025
- Negative Gearing & Capital Gains Tax Explainer
- Home Guarantee Scheme Trends & Insights Report 2024–25
- RBA Annual Report 2025
- Federal Budget Overview 2026–27

---

## Project Structure

```
policybot/
├── src/
│   ├── ingestion.py      # PDF chunking + embedding + ChromaDB storage
│   ├── agent.py          # LangGraph agent (retrieve → assess → generate)
│   ├── api.py            # FastAPI endpoints (/chat, /upload, /health)
│   ├── security.py       # Injection detection, PII redaction, audit logging
│   └── evaluation.py     # LLM-as-judge evaluation framework
├── frontend/
│   └── index.html        # Chat UI (vanilla HTML/CSS/JS)
├── docs/                 # PDF policy documents
├── eval/
│   └── eval_results.json # Evaluation scores
├── prompts/              # System prompt templates
├── Dockerfile
├── docker-compose.yml
└── README.md
```

---

## Setup

### Local

```bash
# Clone the repo
git clone https://github.com/Abby-tingzhi-wang/policybot.git
cd policybot

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
echo "OPENAI_API_KEY=your_key_here" > .env

# Ingest documents
python src/ingestion.py

# Start the API server
PYTHONPATH=src uvicorn src.api:app --reload

# Open frontend
open frontend/index.html
```

### Docker

```bash
docker-compose up --build
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/upload` | Upload and ingest a PDF |
| POST | `/chat` | Ask a question, get a cited answer |

### Example Request

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the land tax rate in Victoria?"}'
```

### Example Response

```json
{
  "answer": "Land tax in Victoria is assessed on the unimproved value of land...",
  "sources": ["LPLC-A-Guide-to-Property-Taxes-in-Victoria-2026.pdf"],
  "flagged": false,
  "question_clean": "What is the land tax rate in Victoria?"
}
```

---

## Security Design

| Threat | Mitigation |
|---|---|
| Prompt injection | Regex pattern matching on 10+ known attack patterns |
| PII exposure in logs | Regex redaction of email, phone, ABN, TFN, credit card before logging |
| Hallucination | Relevance assessment node; escalation if context is insufficient |
| Audit trail | Every request logged to `audit_log.jsonl` with timestamp and flag status |

---

## Author

**Abby Wang**  
Senior Data Analyst | AI/LLM Engineer  
[LinkedIn](https://www.linkedin.com/in/abbywong5524/) · [GitHub](https://github.com/Abby-tingzhi-wang)
