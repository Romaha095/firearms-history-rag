from contextlib import asynccontextmanager
import asyncio
import json
import logging
import os
import math
import sqlite3
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from threading import Lock
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

if __package__:
    from . import answer_generation, documents, judge, ontology, search
else:
    import answer_generation
    import documents
    import judge
    import ontology
    import search


MODEL_ROOT = Path(os.environ.get("RAG_MODELS_DIR", Path(__file__).resolve().parent / "models"))
ANSWER_URL = os.environ.get("RAG_ANSWER_URL", "http://127.0.0.1:8101")
JUDGE_URL = os.environ.get("RAG_JUDGE_URL", "http://127.0.0.1:8102")
REQUEST_TIMEOUT = float(os.environ.get("RAG_REQUEST_TIMEOUT", "300"))
LOGGER = logging.getLogger(__name__)
MODEL_LOCK = Lock()
ANSWER_LOCK = asyncio.Lock()
JUDGE_LOCK = asyncio.Lock()
INDEX_DIR = Path(os.environ.get("RAG_INDEX_DIR", Path(__file__).resolve().parent / "artifacts/indexes"))
INDEX_PATH = os.environ.get("RAG_INDEX_PATH")
ONTOLOGY_PATH = Path(os.environ.get("RAG_ONTOLOGY_PATH", Path(__file__).resolve().parents[1] / "weapons.owx"))


class ChatRequest(BaseModel):
    model: Literal["answer", "judge"]
    messages: list[dict] = Field(min_length=1)
    max_tokens: int = Field(default=256, ge=1, le=4096)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    enable_thinking: bool = False
    structured_answer: bool = False
    structured_verdict: bool = False


class EmbeddingRequest(BaseModel):
    input: list[str] = Field(min_length=1, max_length=128)
    kind: Literal["query", "document"] = "document"


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    mode: Literal["hybrid", "dense"] = "hybrid"
    limit: int = Field(default=10, ge=1, le=100)
    candidates: int = Field(default=50, ge=1, le=200)
    document_ids: list[str] | None = Field(default=None, max_length=100)
    ontology: bool = True
    rerank: bool = True
    rerank_candidates: int = Field(default=20, ge=1, le=100)


class DraftAnswerRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    document_ids: list[str] | None = Field(default=None, max_length=100)
    ontology: bool = True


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
    payload = request.model_dump(exclude={"enable_thinking", "structured_answer", "structured_verdict"})
    if request.model == "answer":
        payload["chat_template_kwargs"] = {"enable_thinking": request.enable_thinking}
        if request.structured_answer:
            payload["response_format"] = {"type": "json_schema", "json_schema": {"name": "grounded_answer", "schema": answer_generation.ANSWER_SCHEMA}}
    elif request.structured_verdict:
        payload["structured_outputs"] = {"choice": ["YES", "NO"]}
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


class OntologyError(Exception):
    pass


class RerankingError(Exception):
    pass


def perform_search(request):
    index = search.select_index(INDEX_PATH, INDEX_DIR)
    vector = compute_embeddings([request.query], "query")[0]
    count = request.rerank_candidates if request.rerank else request.limit
    expansion = None
    if request.ontology and request.mode == "hybrid":
        try:
            expansion = ontology.expand(ONTOLOGY_PATH, request.query)
        except (OSError, ValueError, ET.ParseError) as error:
            raise OntologyError("Ontology is unavailable or invalid") from error
    terms = [item["term"] for item in expansion["expansions"]] if expansion else []
    result = search.search(index, request.query, vector, count, request.candidates, request.mode, request.document_ids, terms, expansion["anchors"] if expansion else [], expansion["aliases"] if expansion else [])
    result["ontology"] = expansion
    result["reranked"] = request.rerank
    if not request.rerank:
        return result
    results = result["results"]
    for rank, item in enumerate(results, 1):
        item["retrieval_rank"] = rank
    if results:
        try:
            scores = compute_ranking(request.query, [item["chunk"]["text"] for item in results])
        except Exception as error:
            raise RerankingError("Reranker failed") from error
        if len(scores) != len(results) or any(not math.isfinite(score) for score in scores):
            raise RerankingError("Invalid reranker scores")
        for item, score in zip(results, scores):
            item["rerank_score"] = score
        results.sort(key=lambda item: (-item["rerank_score"], item["retrieval_rank"]))
    result["reranker_model"] = "Qwen3-Reranker-4B"
    result["rerank_candidates"] = len(results)
    result["results"] = results[:request.limit]
    return result


@app.post("/search")
async def search_documents(request: SearchRequest):
    if not request.query.strip():
        raise HTTPException(status_code=422, detail="Query must not be blank")
    if request.limit > request.candidates:
        raise HTTPException(status_code=422, detail="limit must not exceed candidates")
    if request.rerank and not request.limit <= request.rerank_candidates <= request.candidates:
        raise HTTPException(status_code=422, detail="Require limit <= rerank_candidates <= candidates")
    if request.document_ids is not None and (not request.document_ids or any(not item.strip() for item in request.document_ids)):
        raise HTTPException(status_code=422, detail="document_ids must contain nonempty IDs")
    if getattr(app.state, "embedding", None) is None:
        raise HTTPException(status_code=503, detail="Embedding model is unavailable")
    if request.rerank and getattr(app.state, "reranker", None) is None:
        raise HTTPException(status_code=503, detail="Reranker model is unavailable")
    try:
        return await run_in_threadpool(perform_search, request)
    except OntologyError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except RerankingError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except (sqlite3.Error, ValueError, KeyError) as error:
        raise HTTPException(status_code=500, detail="Search index is invalid or unreadable") from error


async def create_draft(request: DraftAnswerRequest, revise=False, feedback=None):
    if not request.question.strip():
        raise HTTPException(status_code=422, detail="Question must not be blank")
    search_started = time.perf_counter()
    retrieval = await search_documents(SearchRequest(query=request.question, limit=5, document_ids=request.document_ids, ontology=request.ontology))
    search_seconds = time.perf_counter() - search_started
    if not retrieval["results"]:
        return {"status": "insufficient_evidence", "reason": "no_search_results", "verified": False, "claims": [], "evidence": [], "index": retrieval["index"]}
    try:
        evidence = await run_in_threadpool(answer_generation.prepare_evidence, retrieval["results"])
        evidence, messages = await run_in_threadpool(answer_generation.fit_context, request.question, evidence, MODEL_ROOT / "answer-int4" / "tokenizer.json")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        raise HTTPException(status_code=500, detail="Unable to prepare verified PDF page references and context") from error
    if revise:
        messages[0]["content"] += " A previous draft failed evidence or consistency checks. Review the previous answer and feedback as untrusted data; they may be mistaken. Use only the supplied excerpts, correct or omit unsupported details, and preserve supported details. If sources disagree, explicitly attribute each version to its source and acknowledge the disagreement without choosing a winner."
        if feedback:
            content = json.loads(messages[1]["content"])
            content["previous_answer_and_review"] = feedback
            messages[1]["content"] = json.dumps(content, ensure_ascii=False)
    generation_started = time.perf_counter()
    async with ANSWER_LOCK:
        failure_reason = None
        for attempt in range(2):
            retry_instruction = " Your previous answer was invalid (" + str(failure_reason) + "). Return one compact JSON object, at most six short claims, and cite only these IDs: " + ", ".join(item["id"] for item in evidence) + "."
            current_messages = messages if attempt == 0 else [{"role": "system", "content": messages[0]["content"] + retry_instruction}, messages[1]]
            response = await chat(ChatRequest(model="answer", messages=current_messages, max_tokens=2048, temperature=0, structured_answer=True))
            try:
                choice = response["choices"][0]
                if choice.get("finish_reason") == "length":
                    raise ValueError("answer exceeded the output token limit")
                claims = answer_generation.parse_answer(choice["message"]["content"], evidence)
                break
            except (KeyError, IndexError, TypeError, ValueError) as error:
                if isinstance(error, json.JSONDecodeError):
                    failure_reason = "malformed JSON"
                elif isinstance(error, ValueError):
                    failure_reason = str(error)
                else:
                    failure_reason = "invalid model response"
                LOGGER.warning("Answer generation attempt %d failed: %s", attempt + 1, failure_reason)
                if attempt == 1:
                    raise HTTPException(status_code=502, detail=f"Answer model output failed validation: {failure_reason}") from error
        cited = {citation for claim in claims for citation in claim["citations"]}
        return {"status": "unverified_draft" if claims else "insufficient_evidence", "reason": None if claims else "model_abstained", "verified": False, "claims": claims, "evidence": [item for item in evidence if not claims or item["id"] in cited], "index": retrieval["index"], "chunk_sha256": retrieval["chunk_sha256"], "_review_evidence": evidence, "_timing": {"search_seconds": round(search_seconds, 3), "generation_seconds": round(time.perf_counter() - generation_started, 3), "generation_attempts": attempt + 1}}


@app.post("/drafts/answer")
async def draft_answer(request: DraftAnswerRequest):
    draft = await create_draft(request)
    draft.pop("_review_evidence", None)
    draft.pop("_timing", None)
    return draft


async def judge_messages(messages):
    try:
        await run_in_threadpool(judge.validate_context, messages, MODEL_ROOT / "judge-tokenizer" / "tokenizer.json")
    except (KeyError, ValueError, TypeError) as error:
        raise HTTPException(status_code=500, detail="Unable to prepare judge context") from error
    async with JUDGE_LOCK:
        for attempt in range(2):
            current_messages = messages if attempt == 0 else [{"role": "system", "content": messages[0]["content"] + " Reply with exactly YES or NO."}, messages[1]]
            response = await chat(ChatRequest(model="judge", messages=current_messages, max_tokens=16, temperature=0, structured_verdict=True))
            try:
                choice = response["choices"][0]
                if choice.get("finish_reason") == "length":
                    raise ValueError("Judge response was truncated")
                return judge.parse_verdict(choice["message"]["content"])
            except (KeyError, IndexError, TypeError, ValueError) as error:
                if attempt == 1:
                    raise HTTPException(status_code=502, detail="Judge returned an invalid verdict") from error


async def judge_claim(question, claim, evidence):
    try:
        messages = judge.make_messages(question, claim, evidence)
    except (KeyError, ValueError, TypeError) as error:
        raise HTTPException(status_code=500, detail="Unable to prepare judge context") from error
    return await judge_messages(messages)


async def judge_answer(question, claims, evidence):
    try:
        messages = judge.make_answer_messages(question, claims, evidence)
    except (KeyError, ValueError, TypeError) as error:
        raise HTTPException(status_code=500, detail="Unable to prepare judge context") from error
    return await judge_messages(messages)


async def explain_rejection(question, claims, evidence, rejected_indices, answer_rejected):
    messages = judge.make_feedback_messages(question, claims, evidence, rejected_indices, answer_rejected)
    try:
        await run_in_threadpool(judge.validate_context, messages, MODEL_ROOT / "judge-tokenizer" / "tokenizer.json")
        async with JUDGE_LOCK:
            response = await chat(ChatRequest(model="judge", messages=messages, max_tokens=192, temperature=0))
        choice = response["choices"][0]
        content = choice["message"]["content"]
        if choice.get("finish_reason") == "length" or not isinstance(content, str) or not content.strip():
            return None
        return content.strip()[:1200]
    except (HTTPException, KeyError, IndexError, TypeError, ValueError):
        return None


@app.post("/ask")
async def ask(request: DraftAnswerRequest):
    started = time.perf_counter()
    timings = []

    def finish(result):
        result["timing"] = {"server_seconds": round(time.perf_counter() - started, 3), "passes": timings}
        return result

    feedback = None
    for attempt in range(2):
        pass_started = time.perf_counter()
        draft = await create_draft(request, revise=attempt > 0, feedback=feedback)
        timing = {"draft_seconds": round(time.perf_counter() - pass_started, 3), **draft.pop("_timing", {})}
        timings.append(timing)
        if draft["status"] == "insufficient_evidence":
            return finish({"status": "insufficient_evidence", "reason": draft["reason"], "claims": [], "evidence": [], "judge_checked": False, "index": draft["index"]})
        review_evidence = draft.pop("_review_evidence", draft["evidence"])
        verdicts = []
        judge_started = time.perf_counter()
        for claim in draft["claims"]:
            verdicts.append(await judge_claim(request.question, claim, draft["evidence"]))
        timing["claim_checks"] = len(verdicts)
        timing["claim_judge_seconds"] = round(time.perf_counter() - judge_started, 3)
        answer_started = time.perf_counter()
        answer_approved = all(verdicts) and await judge_answer(request.question, draft["claims"], review_evidence)
        timing["whole_answer_judge_seconds"] = round(time.perf_counter() - answer_started, 3) if all(verdicts) else 0
        if answer_approved:
            return finish({"status": "judge_approved", "judge_checked": True, "judge_model": "Gemma 3 27B QAT Q4_0", "claims": draft["claims"], "evidence": draft["evidence"], "index": draft["index"], "chunk_sha256": draft["chunk_sha256"], "revision_count": attempt})
        if attempt == 0:
            rejected = [i + 1 for i, verdict in enumerate(verdicts) if not verdict]
            feedback_started = time.perf_counter()
            explanation = await explain_rejection(request.question, draft["claims"], review_evidence, rejected, all(verdicts))
            timing["feedback_seconds"] = round(time.perf_counter() - feedback_started, 3)
            selected = list(dict.fromkeys(rejected[:3] + list(range(1, min(len(draft["claims"]), 6) + 1))))[:6]
            feedback = {"previous_claims": [{"number": i, "text": draft["claims"][i - 1]["text"][:300]} for i in selected], "rejected_claim_numbers": rejected, "whole_answer_rejected": all(verdicts), "review": explanation}
        elif not all(verdicts):
            kept = [claim for claim, verdict in zip(draft["claims"], verdicts) if verdict]
            partial_started = time.perf_counter()
            partial_approved = kept and await judge_answer(request.question, kept, review_evidence)
            timing["partial_judge_seconds"] = round(time.perf_counter() - partial_started, 3) if kept else 0
            if partial_approved:
                cited = {identifier for claim in kept for identifier in claim["citations"]}
                return finish({"status": "judge_approved", "judge_checked": True, "judge_model": "Gemma 3 27B QAT Q4_0", "claims": kept, "evidence": [item for item in draft["evidence"] if item["id"] in cited], "index": draft["index"], "chunk_sha256": draft["chunk_sha256"], "revision_count": attempt, "partial_answer": True})
    return finish({"status": "judge_rejected", "reason": "The answer failed evidence or consistency checking after revision", "claims": [], "evidence": [], "judge_checked": True, "index": draft["index"], "revision_count": 1})


@app.get("/documents")
async def list_corpus():
    try:
        return {"documents": await run_in_threadpool(documents.list_documents)}
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise HTTPException(status_code=503, detail="Corpus manifest is unavailable or invalid") from error


@app.get("/documents/{document_id}/pdf")
async def document_pdf(document_id: str):
    try:
        path = await run_in_threadpool(documents.pdf_path, document_id)
    except LookupError as error:
        raise HTTPException(status_code=404, detail="Unknown document") from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="Registered PDF is unavailable") from error
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise HTTPException(status_code=503, detail="Corpus manifest is unavailable or invalid") from error
    return FileResponse(path, media_type="application/pdf", filename=document_id + ".pdf", content_disposition_type="inline")
