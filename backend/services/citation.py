import httpx
import os
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from .gemma import USER_TYPE_SYSTEM_PROMPTS

SEMANTIC_SCHOLAR_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
PAPER_FIELDS = "title,authors,year,abstract,citationCount,influentialCitationCount,tldr"

CITATION_ANALYSIS_PROMPT = (
    "You are analyzing a research paper based on its metadata.\n\n"
    "Paper metadata:\n{metadata}\n\n"
    "Original citation text: {citation_text}\n\n"
    "Produce a structured analysis with exactly these 4 sections:\n\n"
    "**Paper Identity**\n"
    "[Full title, authors, year]\n\n"
    "**Core Contribution**\n"
    "[What this paper contributes — based on abstract and TLDR]\n\n"
    "**Impact & Reach**\n"
    "[Citation count context — is this highly cited? Influential? Niche?]\n\n"
    "**Why It's Cited**\n"
    "[Why would other papers cite this work]\n\n"
    "If a section cannot be determined, write 'Not found in database'."
)

NO_RESULT_PROMPT = (
    "The citation '{citation_text}' was not found in the Semantic Scholar database.\n"
    "Based on the citation text alone, provide:\n"
    "- Likely authors and year\n"
    "- Probable topic area\n"
    "- Suggestion for manual search\n"
    "Be honest about what is uncertain."
)

class CitationService:
    async def fetch_paper_metadata(self, citation_text: str) -> dict | None:
        query = citation_text[:150]
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                response = await client.get(
                    SEMANTIC_SCHOLAR_URL,
                    params={"query": query, "fields": PAPER_FIELDS, "limit": 1}
                )
                data = response.json()
                papers = data.get("data", [])
                return papers[0] if papers else None
        except Exception:
            return None

    async def stream_citation_analysis(self, citation_text: str, user_type: str, session_id: str):
        metadata = await self.fetch_paper_metadata(citation_text)
        system_prompt = USER_TYPE_SYSTEM_PROMPTS.get(user_type, USER_TYPE_SYSTEM_PROMPTS["default"])
        llm = ChatGoogleGenerativeAI(model=os.getenv("MODEL_NAME", "gemma-4-31b-it"), streaming=True)

        if metadata:
            tldr = metadata.get("tldr") or {}
            tldr_text = tldr.get("text", "N/A")
            authors = ", ".join(a.get("name", "") for a in metadata.get("authors", [])[:4])
            metadata_str = (
                f"Title: {metadata.get('title', 'N/A')}\n"
                f"Authors: {authors}\n"
                f"Year: {metadata.get('year', 'N/A')}\n"
                f"Citations: {metadata.get('citationCount', 'N/A')}\n"
                f"Influential Citations: {metadata.get('influentialCitationCount', 'N/A')}\n"
                f"Abstract: {metadata.get('abstract', 'N/A')[:500]}\n"
                f"TLDR: {tldr_text}"
            )
            chain = ChatPromptTemplate.from_messages([
                ("system", system_prompt),
                ("human", CITATION_ANALYSIS_PROMPT)
            ]) | llm | StrOutputParser()

            async for chunk in chain.astream({"metadata": metadata_str, "citation_text": citation_text}):
                yield f"data: {chunk}\n\n"
        else:
            chain = ChatPromptTemplate.from_messages([
                ("system", system_prompt),
                ("human", NO_RESULT_PROMPT)
            ]) | llm | StrOutputParser()

            async for chunk in chain.astream({"citation_text": citation_text}):
                yield f"data: {chunk}\n\n"

        yield "data: [DONE]\n\n"

citation_service = CitationService()
