"""
LogicHover — Analyze Router
Endpoints: /api/upload-document, /api/analyze (SSE), /api/reset-index
Handles SSE streaming for primary + secondary actions.

Engineering rules:
- Action-aware retrieval budgets (translate/summarize skip or reduce retrieval)
- No-buffer SSE headers for true real-time streaming
- Intelligent context compaction with deduplication
"""

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from services.rag import rag_service
from services.gemma import stream_gemma_response, stream_comparison, stream_literature_review
from services.citation import citation_service
from services.graph import graph_service
from typing import Optional
import json
import asyncio
import hashlib

router = APIRouter()

VALID_ACTIONS = [
    "explain", "simplify", "summarize", "enhance",
    "more_details", "give_example", "followup",
    "eli5", "flashcards", "quiz", "key_terms",
    "examples", "mnemonics", "research_paper"
]

# ── Action-specific retrieval budgets ──────────────────────────────────────────
# Actions that don't need heavy context get lower budgets and timeouts.
_RETRIEVAL_CONFIG = {
    "enhance":      {"top_k": 3, "timeout": 1.2, "max_chars": 2400},
    "summarize":    {"top_k": 3, "timeout": 1.0, "max_chars": 2400},
    "simplify":     {"top_k": 3, "timeout": 1.0, "max_chars": 2400},
    "explain":      {"top_k": 5, "timeout": 1.5, "max_chars": 4000},
    "more_details": {"top_k": 5, "timeout": 1.5, "max_chars": 4000},
    "give_example": {"top_k": 4, "timeout": 1.2, "max_chars": 3000},
    "followup":     {"top_k": 5, "timeout": 1.5, "max_chars": 4000},
}
_DEFAULT_RETRIEVAL = {"top_k": 5, "timeout": 1.5, "max_chars": 3600}


class UploadDocumentRequest(BaseModel):
    text: str


class UploadDocumentResponse(BaseModel):
    chunks_indexed: int
    message: str


class AnalyzeRequest(BaseModel):
    selected_text: str
    context_text: str = ""          # backward compatible
    action: str = "explain"
    prev_response: str = ""         # backward compatible
    previous_response: str = ""
    conversation_context: str = ""
    followup_question: str = ""
    request_id: Optional[str] = Field(default=None)
    user_type: str = "default"
    user_level: str = "default"
    session_id: str = "global"

class CompareRequest(BaseModel):
    text_a: str
    text_b: str
    user_type: str = "default"

class LiteratureReviewRequest(BaseModel):
    highlights: list[str]
    topic: str = ""
    user_type: str = "default"

class CitationRequest(BaseModel):
    citation_text: str
    user_type: str = "default"
    session_id: str = "global"

class KnowledgeGraphRequest(BaseModel):
    session_id: str
    user_type: str = "default"


def _summarize_conversation_context(raw_context: str) -> str:
    """Convert serialized action history JSON to compact, model-friendly text."""
    if not raw_context.strip():
        return ""
    try:
        parsed = json.loads(raw_context)
    except Exception:
        # Fallback for non-JSON clients
        return raw_context.strip()[:1600]

    if not isinstance(parsed, list):
        return raw_context.strip()[:1600]

    lines = []
    for item in parsed[-4:]:
        if not isinstance(item, dict):
            continue
        action = str(item.get("action", "")).strip()
        question = str(item.get("followup_question", "")).strip()
        response = str(item.get("response", "")).strip()
        response = response.replace("\n", " ").strip()
        if len(response) > 300:
            response = response[:300] + "..."
        if question:
            lines.append(f"- action={action}; followup={question}; answer={response}")
        else:
            lines.append(f"- action={action}; answer={response}")
    return "\n".join(lines)


def _deduplicate_chunks(chunks: list[str], threshold: float = 0.7) -> list[str]:
    """Remove near-duplicate chunks by comparing word-level Jaccard similarity."""
    if len(chunks) <= 1:
        return chunks

    def _word_set(text: str) -> set[str]:
        return {w.lower().strip() for w in text.split() if len(w.strip()) > 2}

    kept: list[str] = []
    kept_word_sets: list[set[str]] = []

    for chunk in chunks:
        ws = _word_set(chunk)
        if not ws:
            continue
        is_dup = False
        for kws in kept_word_sets:
            intersection = len(ws & kws)
            union = len(ws | kws)
            if union > 0 and (intersection / union) >= threshold:
                is_dup = True
                break
        if not is_dup:
            kept.append(chunk)
            kept_word_sets.append(ws)

    return kept


def _compact_retrieved_context(
    retrieved: list[dict],
    max_total_chars: int = 4000,
) -> tuple[list[str], list[dict]]:
    """Intelligent context compaction: deduplicate, preserve semantic richness.

    Unlike naive truncation, this:
    1. Deduplicates near-identical chunks first
    2. Keeps each chunk at its natural length (up to per-chunk cap)
    3. Preserves technical relationships, examples, and terminology
    """
    raw_chunks: list[str] = []
    raw_metas: list[dict] = []

    for item in retrieved:
        content = str(item.get("content", "")).strip()
        metadata = item.get("metadata", {}) or {}
        if content:
            raw_chunks.append(content)
            raw_metas.append(metadata)

    # Deduplicate similar chunks
    deduped = _deduplicate_chunks(raw_chunks)
    # Map back to metadata
    deduped_set = set()
    chunks: list[str] = []
    metas: list[dict] = []
    for content, metadata in zip(raw_chunks, raw_metas):
        if content in deduped and content not in deduped_set:
            chunks.append(content)
            metas.append(metadata)
            deduped_set.add(content)

    # Apply budget while preserving chunk integrity
    final_chunks: list[str] = []
    final_metas: list[dict] = []
    remaining = max_total_chars

    for content, metadata in zip(chunks, metas):
        # Prefer to keep chunks whole; only clip very long ones
        per_chunk_max = min(1200, remaining)
        clipped = content[:per_chunk_max]
        if not clipped:
            break
        final_chunks.append(clipped)
        final_metas.append(metadata)
        remaining -= len(clipped)
        if remaining <= 0:
            break

    return final_chunks, final_metas


@router.post("/upload-document", response_model=UploadDocumentResponse)
async def upload_document(request: UploadDocumentRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    result = await rag_service.add_document(request.text)
    return UploadDocumentResponse(
        chunks_indexed=result["chunks_indexed"],
        message=f"✅ Successfully indexed {result['chunks_indexed']} chunks"
    )


@router.post("/analyze")
async def analyze(request: AnalyzeRequest):
    if not request.selected_text.strip():
        raise HTTPException(status_code=400, detail="selected_text cannot be empty")
    if request.action not in VALID_ACTIONS and request.action not in ["eli5", "flashcards", "quiz", "key_terms", "examples", "mnemonics", "research_paper"]:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid action."
        )

    previous_response = request.previous_response or request.prev_response or ""
    followup_question = request.followup_question or request.context_text or ""
    contextual_query = request.selected_text
    if followup_question:
        contextual_query = f"{request.selected_text}\n{followup_question}"

    conversation_summary = _summarize_conversation_context(request.conversation_context)

    # Action-aware retrieval config
    rcfg = _RETRIEVAL_CONFIG.get(request.action, _DEFAULT_RETRIEVAL)

    async def event_stream():
        # Immediate signal so UI is responsive before retrieval/generation finishes.
        yield f"data: {json.dumps({'type': 'status', 'content': 'Preparing response...'}, ensure_ascii=False)}\n\n"

        try:
            retrieved = await asyncio.wait_for(
                rag_service.retrieve(contextual_query, top_k=rcfg["top_k"], session_id=request.session_id),
                timeout=rcfg["timeout"],
            )
        except asyncio.TimeoutError:
            retrieved = []

        context_chunks, context_meta = _compact_retrieved_context(
            retrieved, max_total_chars=rcfg["max_chars"]
        )

        async for event in stream_gemma_response(
            selected_text=request.selected_text,
            context_chunks=context_chunks,
            action=request.action,
            prev_response=previous_response,
            conversation_context=conversation_summary,
            followup_question=followup_question,
            context_metadata=context_meta,
            request_id=request.request_id,
            user_type=request.user_type,
            user_level=request.user_level,
        ):
            yield event

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
            "Content-Type": "text/event-stream; charset=utf-8",
            "Transfer-Encoding": "chunked",
        },
    )


@router.post("/reset-index")
async def reset_index(session_id: str = "global"):
    """Reset the FAISS index — useful during demos to start fresh."""
    await rag_service.reset_index(session_id=session_id)
    return {"message": "✅ Index reset successfully"}

@router.post("/compare")
async def compare_texts(request: CompareRequest):
    return StreamingResponse(
        stream_comparison(
            text_a=request.text_a,
            text_b=request.text_b,
            user_type=request.user_type
        ),
        media_type="text/event-stream"
    )

@router.post("/literature-review")
async def generate_literature_review(request: LiteratureReviewRequest):
    if len(request.highlights) < 2:
        raise HTTPException(status_code=400, detail="At least 2 highlights required")
    if len(request.highlights) > 30:
        raise HTTPException(status_code=400, detail="Maximum 30 highlights allowed")
    return StreamingResponse(
        stream_literature_review(
            highlights=request.highlights,
            topic=request.topic,
            user_type=request.user_type
        ),
        media_type="text/event-stream"
    )

@router.post("/citation")
async def analyze_citation(request: CitationRequest):
    return StreamingResponse(
        citation_service.stream_citation_analysis(
            citation_text=request.citation_text,
            user_type=request.user_type,
            session_id=request.session_id
        ),
        media_type="text/event-stream"
    )

@router.post("/knowledge-graph")
async def generate_knowledge_graph(request: KnowledgeGraphRequest):
    memories = await rag_service.get_session_summary(request.session_id)
    if not memories:
        raise HTTPException(status_code=400, detail="No session memory found")
    graph_data = await graph_service.extract_graph(
        texts=memories,
        user_type=request.user_type
    )
    return graph_data

@router.post("/session/save")
async def save_to_session(session_id: str, text: str):
    """Save text to a specific session's FAISS index"""
    await rag_service.add_document(text, session_id=session_id)
    return {"status": "ok"}

@router.get("/session/{session_id}/memory")
async def get_session_memory(session_id: str):
    """Return list of texts saved in this session"""
    memories = await rag_service.get_session_summary(session_id)
    return {"memories": memories, "count": len(memories)}

@router.delete("/session/{session_id}")
async def clear_session_endpoint(session_id: str):
    """Clear a session's memory"""
    await rag_service.clear_session(session_id)
    return {"status": "ok"}
