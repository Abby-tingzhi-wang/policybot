"""
PolicyBot - FastAPI Backend
Endpoints: /chat, /upload, /health
"""

import os
import shutil
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from agent import ask
from ingestion import load_pdf, split_documents, create_vectorstore, load_vectorstore
from security import check_prompt_injection, redact_pii, log_request

load_dotenv()

app = FastAPI(title="PolicyBot API", version="1.0.0")
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DOCS_DIR = "./docs"
Path(DOCS_DIR).mkdir(exist_ok=True)


# --- Schemas ---
class ChatRequest(BaseModel):
    question: str

class ChatResponse(BaseModel):
    answer: str
    sources: list[str]
    flagged: bool
    question_clean: str


# --- Endpoints ---
@app.get("/health")
def health():
    return {"status": "ok", "message": "PolicyBot is running"}


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """Upload a PDF and ingest it into ChromaDB."""
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    file_path = os.path.join(DOCS_DIR, file.filename)
    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Ingest the new PDF
    pages = load_pdf(file_path)
    chunks = split_documents(pages)
    create_vectorstore(chunks)

    return {
        "message": f"Successfully uploaded and ingested {file.filename}",
        "pages": len(pages),
        "chunks": len(chunks)
    }


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """Send a question and get an answer from the agent."""
    question = request.question

    # Security: check for prompt injection
    flagged, reason = check_prompt_injection(question)

    # Security: redact PII from question before logging
    question_clean = redact_pii(question)

    # Log the request
    log_request(question_clean, flagged=flagged, flag_reason=reason if flagged else None)

    if flagged:
        return ChatResponse(
            answer="Your question was flagged for security reasons. Please rephrase and try again.",
            sources=[],
            flagged=True,
            question_clean=question_clean
        )

    # Run agent
    result = ask(question)

    # Clean up source paths for display
    sources = [s.replace("./docs/", "") for s in result.get("sources", [])]

    return ChatResponse(
        answer=result["answer"],
        sources=sources,
        flagged=False,
        question_clean=question_clean
    )
