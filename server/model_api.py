from contextlib import asynccontextmanager
import os
from pathlib import Path
from threading import Lock
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool


MODEL_ROOT = Path(os.environ.get("RAG_MODELS_DIR", Path(__file__).resolve().parent / "models"))
ANSWER_URL = os.environ.get("RAG_ANSWER_URL", "http://127.0.0.1:8101")
JUDGE_URL = os.environ.get("RAG_JUDGE_URL", "http://127.0.0.1:8102")
REQUEST_TIMEOUT = float(os.environ.get("RAG_REQUEST_TIMEOUT", "300"))
MODEL_LOCK = Lock()


class ChatRequest(BaseModel):
    model: Literal["answer", "judge"]
    messages: list[dict] = Field(min_length=1)
    max_tokens: int = Field(default=256, ge=1, le=4096)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    enable_thinking: bool = False


class EmbeddingRequest(BaseModel):
    input: list[str] = Field(min_length=1, max_length=128)
    kind: Literal["query", "document"] = "document"


class RerankRequest(BaseModel):
    query: str = Field(min_length=1)
    documents: list[str] = Field(min_length=1, max_length=128)


def load_models():
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable for embedding and reranking models")
    embedding = SentenceTransformer(
        str(MODEL_ROOT / "embedding"), device="cuda:0", local_files_only=True,
        model_kwargs={"torch_dtype": torch.bfloat16},
    )
    embedding.max_seq_length = 2048
    reranker = CrossEncoder(
        str(MODEL_ROOT / "reranker"), device="cuda:0", local_files_only=True,
        model_kwargs={"torch_dtype": torch.bfloat16}, max_length=2048,
    )
    return embedding, reranker


@asynccontextmanager
async def lifespan(app):
    app.state.embedding, app.state.reranker = await run_in_threadpool(load_models)
    yield


app = FastAPI(title="Firearms RAG model gateway", lifespan=lifespan)


async def backend_ready(url):
    try:
        async with httpx.AsyncClient(timeout=3.0, trust_env=False) as client:
            response = await client.get(url + "/health")
            return response.status_code == 200
    except httpx.HTTPError:
        return False


@app.get("/health")
async def health():
    ready = {
        "answer": await backend_ready(ANSWER_URL),
        "judge": await backend_ready(JUDGE_URL),
        "embedding": getattr(app.state, "embedding", None) is not None,
        "reranker": getattr(app.state, "reranker", None) is not None,
    }
    if not all(ready.values()):
        raise HTTPException(status_code=503, detail=ready)
    return {"status": "ready", "models": ready}


@app.post("/models/chat")
async def chat(request: ChatRequest):
    base_url = ANSWER_URL if request.model == "answer" else JUDGE_URL
    payload = request.model_dump(exclude={"enable_thinking"})
    if request.model == "answer":
        payload["chat_template_kwargs"] = {"enable_thinking": request.enable_thinking}
    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT, trust_env=False) as client:
            response = await client.post(base_url + "/v1/chat/completions", json=payload)
    except httpx.TimeoutException as error:
        raise HTTPException(status_code=504, detail="Model request timed out") from error
    except httpx.HTTPError as error:
        raise HTTPException(status_code=503, detail="Model service is unavailable") from error
    if response.is_error:
        raise HTTPException(status_code=502, detail=f"Model backend returned HTTP {response.status_code}")
    return response.json()


def compute_embeddings(inputs, kind):
    with MODEL_LOCK:
        options = {"normalize_embeddings": True, "batch_size": 8, "show_progress_bar": False}
        if kind == "query":
            options["prompt_name"] = "query"
        return app.state.embedding.encode(inputs, **options).tolist()


@app.post("/models/embeddings")
async def embeddings(request: EmbeddingRequest):
    vectors = await run_in_threadpool(compute_embeddings, request.input, request.kind)
    return {"model": "Qwen3-Embedding-8B", "kind": request.kind, "vectors": vectors}


def compute_ranking(query, documents):
    with MODEL_LOCK:
        scores = app.state.reranker.predict([(query, document) for document in documents], batch_size=4, show_progress_bar=False)
        return [float(score) for score in scores]


@app.post("/models/rerank")
async def rerank(request: RerankRequest):
    scores = await run_in_threadpool(compute_ranking, request.query, request.documents)
    ranking = sorted(({"index": index, "score": score} for index, score in enumerate(scores)), key=lambda item: item["score"], reverse=True)
    return {"model": "Qwen3-Reranker-4B", "results": ranking}
