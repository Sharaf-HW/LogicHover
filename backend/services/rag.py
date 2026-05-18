"""
LogicHover — RAG Service
LangChain + FAISS vector store with async-safe operations.

Engineering rules enforced:
- Every FAISS blocking call wrapped in asyncio.to_thread()
- Every FAISS call wrapped in try/except
- asyncio.Lock() protects all write operations
- Retrieval result caching with automatic invalidation on index mutation
"""

from services.embeddings import GeminiEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from utils.chunker import chunk_text
import asyncio
import os
import time
from typing import Any
from collections import OrderedDict
from dotenv import load_dotenv

load_dotenv()

FAISS_INDEX_PATH = os.getenv("FAISS_INDEX_PATH", "./faiss_index")

embeddings = GeminiEmbeddings()

# ── Retrieval cache ──────────────────────────────────────────────────────────
_RETRIEVAL_CACHE: "OrderedDict[str, tuple[float, list[dict]]]" = OrderedDict()
_RETRIEVAL_CACHE_MAX = 100
_RETRIEVAL_CACHE_TTL = 300  # 5 minutes


class RAGService:
    """Async-safe FAISS vector store manager with write locking and retrieval caching."""

    def __init__(self):
        self.embeddings = embeddings
        self.vectorstore = None
        self._lock = asyncio.Lock()
        self._index_version = 0  # Incremented on every write to invalidate cache
        self._sessions: "OrderedDict[str, Any]" = OrderedDict()
        self._session_locks: dict[str, asyncio.Lock] = {}

    def _get_or_create_lock(self, session_id: str) -> asyncio.Lock:
        if session_id not in self._session_locks:
            self._session_locks[session_id] = asyncio.Lock()
        return self._session_locks[session_id]

    def _enforce_session_limit(self):
        while len(self._sessions) > 50:
            oldest_session_id, _ = self._sessions.popitem(last=False)
            self._session_locks.pop(oldest_session_id, None)

    async def initialize(self):
        """Asynchronously load the existing index on startup."""
        await asyncio.to_thread(self._load_existing_index)

    def _load_existing_index(self):
        """Load persisted FAISS index from disk at startup (synchronous context)."""
        try:
            if os.path.exists(FAISS_INDEX_PATH):
                self.vectorstore = FAISS.load_local(
                    FAISS_INDEX_PATH,
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
                print("FAISS index loaded from disk")
            else:
                print("No existing index - starting fresh")
        except Exception as e:
            print(f"Failed to load FAISS index: {e} - starting fresh")
            self.vectorstore = None

    def _invalidate_cache(self):
        """Clear retrieval cache when index changes."""
        self._index_version += 1
        _RETRIEVAL_CACHE.clear()

    async def add_document(self, text: str, source: str = "uploaded_document", session_id: str = "global") -> dict:
        """Chunk text, embed, and add to FAISS. Write-locked to prevent races."""
        lock = self._lock if session_id == "global" else self._get_or_create_lock(session_id)
        async with lock:
            try:
                chunks = await asyncio.to_thread(chunk_text, text)
                if not chunks:
                    return {"chunks_indexed": 0}

                docs = [
                    Document(
                        page_content=chunk,
                        metadata={
                            "source": source,
                            "chunk_index": idx,
                            "chunk_total": len(chunks),
                        }
                    )
                    for idx, chunk in enumerate(chunks)
                ]

                if session_id == "global":
                    if self.vectorstore is None:
                        self.vectorstore = await asyncio.to_thread(
                            FAISS.from_documents, docs, self.embeddings
                        )
                    else:
                        await asyncio.to_thread(
                            self.vectorstore.add_documents, docs
                        )
                    await asyncio.to_thread(
                        self.vectorstore.save_local, FAISS_INDEX_PATH
                    )
                    self._invalidate_cache()
                else:
                    if session_id not in self._sessions:
                        self._sessions[session_id] = await asyncio.to_thread(
                            FAISS.from_documents, docs, self.embeddings
                        )
                    else:
                        await asyncio.to_thread(
                            self._sessions[session_id].add_documents, docs
                        )
                    self._sessions.move_to_end(session_id)
                    self._enforce_session_limit()

                print(f"Indexed {len(chunks)} chunks - saved to {'disk' if session_id == 'global' else session_id}")
                return {"chunks_indexed": len(chunks)}

            except Exception as e:
                print(f"add_document error: {e}")
                return {"chunks_indexed": 0}

    async def reset_index(self, session_id: str = "global") -> None:
        """Delete the FAISS index from memory and disk. Write-locked."""
        lock = self._lock if session_id == "global" else self._get_or_create_lock(session_id)
        async with lock:
            try:
                if session_id == "global":
                    self.vectorstore = None
                    import shutil
                    if os.path.exists(FAISS_INDEX_PATH):
                        await asyncio.to_thread(shutil.rmtree, FAISS_INDEX_PATH)
                    self._invalidate_cache()
                    print("FAISS index reset")
                else:
                    self._sessions.pop(session_id, None)
                    print(f"FAISS session {session_id} reset")
            except Exception as e:
                print(f"reset_index error: {e}")

    async def get_session_summary(self, session_id: str) -> list[str]:
        """Return stored chunk texts for a session"""
        if session_id == "global" or session_id not in self._sessions:
            return []
        index = self._sessions[session_id]
        if not index:
            return []
        docs = list(index.docstore._dict.values())
        return [d.page_content for d in docs]

    async def clear_session(self, session_id: str) -> None:
        """Remove session index and lock"""
        if session_id == "global":
            return
        async with self._get_or_create_lock(session_id):
            self._sessions.pop(session_id, None)
            self._session_locks.pop(session_id, None)

    def list_sessions(self) -> list[str]:
        """Return active session IDs"""
        return list(self._sessions.keys())

    @staticmethod
    def _keyword_overlap_score(query: str, content: str) -> float:
        query_terms = {t.strip().lower() for t in query.split() if len(t.strip()) > 2}
        if not query_terms:
            return 0.0
        content_lower = content.lower()
        hits = sum(1 for term in query_terms if term in content_lower)
        return hits / max(len(query_terms), 1)

    @staticmethod
    def _source_priority_score(source: str) -> float:
        # Higher value => higher priority
        priorities = {
            "uploaded_document": 1.0,
            "conversation": 0.7,
            "external": 0.4,
        }
        return priorities.get(source, 0.5)

    def _merge_adjacent_chunks(self, docs: list[Document]) -> list[Document]:
        if not docs:
            return []
        sorted_docs = sorted(
            docs,
            key=lambda d: (
                str(d.metadata.get("source", "")),
                int(d.metadata.get("chunk_index", 0)),
            ),
        )
        merged: list[Document] = []
        current = sorted_docs[0]
        for nxt in sorted_docs[1:]:
            same_source = nxt.metadata.get("source") == current.metadata.get("source")
            c_idx = int(current.metadata.get("chunk_index", -10))
            n_idx = int(nxt.metadata.get("chunk_index", -20))
            if same_source and n_idx == c_idx + 1:
                current = Document(
                    page_content=f"{current.page_content}\n\n{nxt.page_content}",
                    metadata={
                        **current.metadata,
                        "chunk_index_end": n_idx,
                    },
                )
            else:
                merged.append(current)
                current = nxt
        merged.append(current)
        return merged

    async def retrieve(self, query: str, top_k: int = 5, session_id: str = "global") -> list[dict[str, Any]]:
        """Similarity search with reranking, caching, and metadata preservation."""
        vs = self.vectorstore if session_id == "global" else self._sessions.get(session_id)
        if vs is None:
            return []

        # Check cache
        cache_key = f"{query}|{top_k}|v{self._index_version}"
        cached = _RETRIEVAL_CACHE.get(cache_key)
        if cached:
            ts, results = cached
            if (time.time() - ts) < _RETRIEVAL_CACHE_TTL:
                _RETRIEVAL_CACHE.move_to_end(cache_key)
                return results
            else:
                del _RETRIEVAL_CACHE[cache_key]

        try:
            # Fetch extra candidates, then rerank semantically + lexical overlap.
            candidates = await asyncio.to_thread(
                vs.similarity_search_with_relevance_scores, query, k=max(top_k * 2, 10)
            )
            if not candidates:
                return []

            scored_docs: list[tuple[Document, float]] = []
            for doc, similarity in candidates:
                keyword_score = self._keyword_overlap_score(query, doc.page_content)
                source_score = self._source_priority_score(str(doc.metadata.get("source", "")))
                # similarity_search_with_relevance_scores returns higher is better.
                final_score = (float(similarity) * 0.6) + (keyword_score * 0.25) + (source_score * 0.15)
                scored_docs.append((doc, final_score))

            reranked_docs = [d for d, _ in sorted(scored_docs, key=lambda x: x[1], reverse=True)[:top_k]]
            merged_docs = self._merge_adjacent_chunks(reranked_docs)

            results = [
                {
                    "content": d.page_content,
                    "metadata": d.metadata,
                }
                for d in merged_docs[:top_k]
            ]

            # Store in cache
            _RETRIEVAL_CACHE[cache_key] = (time.time(), results)
            _RETRIEVAL_CACHE.move_to_end(cache_key)
            while len(_RETRIEVAL_CACHE) > _RETRIEVAL_CACHE_MAX:
                _RETRIEVAL_CACHE.popitem(last=False)

            return results
        except Exception as e:
            print(f"retrieve error: {e}")
            return []


rag_service = RAGService()


if __name__ == "__main__":
    import asyncio as _asyncio

    async def _test():
        doc = (
            "RTL synthesis converts HDL code into a gate-level netlist using standard cells. "
            "Timing closure ensures all signals propagate within one clock period. "
            "Setup violation occurs when data arrives too late at a flip-flop. "
            "Hold violation happens when data changes too early before hold time. "
            "The critical path is the longest combinational path determining max frequency. "
            "STA verifies timing without running a full simulation."
        )

        result = await rag_service.add_document(doc)
        print(f"Indexed: {result}")

        results = await rag_service.retrieve("setup violation")
        print(f"Results for 'setup violation': {len(results)}")
        for i, r in enumerate(results, 1):
            print(f"  [{i}] {r['content'][:100]}...")

        exists = os.path.exists(FAISS_INDEX_PATH)
        print(f"FAISS folder exists on disk: {exists}")

    _asyncio.run(_test())
