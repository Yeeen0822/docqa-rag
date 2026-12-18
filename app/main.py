import hashlib
import logging

from fastapi import FastAPI

from .rag import RagIndex, generate_answer
from .schemas import AskRequest, AskResponse, DocumentIn, Source

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
audit = logging.getLogger("audit")

app = FastAPI(title="DocQA RAG API", version="1.0.0")
index = RagIndex()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/documents", status_code=201)
def add_document(doc: DocumentIn) -> dict:
    n_chunks = index.add_document(doc.doc_id, doc.text)
    audit.info("document_added id=%s chunks=%d", doc.doc_id, n_chunks)
    return {"doc_id": doc.doc_id, "chunks": n_chunks}


@app.get("/documents")
def list_documents() -> dict:
    return index.documents()


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    hits = index.search(req.question, req.top_k)
    answer, mode = generate_answer(req.question, hits)
    # audit log stores a hash, not the raw question (PII protection)
    q_hash = hashlib.sha256(req.question.encode()).hexdigest()[:12]
    audit.info("ask q=%s hits=%d mode=%s", q_hash, len(hits), mode)
    return AskResponse(
        answer=answer,
        mode=mode,
        sources=[Source(doc_id=c.doc_id, score=round(s, 3), text=c.text) for c, s in hits],
    )
