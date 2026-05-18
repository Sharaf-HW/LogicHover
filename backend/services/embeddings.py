"""
LogicHover — Custom Embeddings Wrapper
Uses the google-generativeai REST SDK directly instead of the gRPC-based
langchain-google-genai wrapper, which suffers from 504 Deadline Exceeded
errors with the current SDK version pinned for LangChain 0.2.x compatibility.
"""

from langchain_core.embeddings import Embeddings
import google.generativeai as genai
import os
from dotenv import load_dotenv

load_dotenv()

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

EMBEDDING_MODEL = "models/gemini-embedding-001"


class GeminiEmbeddings(Embeddings):
    """LangChain-compatible embeddings using google.generativeai REST API."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of documents."""
        results = []
        for text in texts:
            response = genai.embed_content(
                model=EMBEDDING_MODEL,
                content=text,
                task_type="retrieval_document"
            )
            results.append(response["embedding"])
        return results

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query."""
        response = genai.embed_content(
            model=EMBEDDING_MODEL,
            content=text,
            task_type="retrieval_query"
        )
        return response["embedding"]
