import os
import json
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from .gemma import USER_TYPE_SYSTEM_PROMPTS

GRAPH_EXTRACTION_PROMPT = (
    "You are extracting a knowledge graph from research notes.\n\n"
    "Notes:\n{notes}\n\n"
    "Respond with ONLY a valid JSON object — no preamble, no markdown fences:\n"
    "{{\n"
    "  \"nodes\": [\n"
    "    {{\"id\": \"snake_case_id\", \"label\": \"Concept Name\", \"type\": \"concept|method|finding|author|dataset\"}}\n"
    "  ],\n"
    "  \"edges\": [\n"
    "    {{\"source\": \"id1\", \"target\": \"id2\", \"relation\": \"uses|builds_on|contradicts|supports|introduces\"}}\n"
    "  ]\n"
    "}}\n\n"
    "Rules:\n"
    "- Maximum 20 nodes\n"
    "- Maximum 30 edges\n"
    "- Node IDs must be snake_case and unique\n"
    "- Every edge source and target must match an existing node ID\n"
    "- Only extract concepts clearly present in the notes\n"
    "- Return ONLY the JSON object, nothing else"
)

class GraphService:
    async def extract_graph(self, texts: list[str], user_type: str) -> dict:
        notes = "\n---\n".join(texts[:20])
        llm = ChatGoogleGenerativeAI(model=os.getenv("MODEL_NAME", "gemma-4-31b-it"), streaming=False)
        chain = ChatPromptTemplate.from_messages([
            ("system", "You are a knowledge extraction system. Always respond with valid JSON only."),
            ("human", GRAPH_EXTRACTION_PROMPT)
        ]) | llm | StrOutputParser()

        raw = await chain.ainvoke({"notes": notes})
        raw = raw.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        raw = raw.strip()

        try:
            graph = json.loads(raw)
            assert "nodes" in graph and "edges" in graph
            graph["nodes"] = graph["nodes"][:20]
            graph["edges"] = graph["edges"][:30]
            return graph
        except Exception:
            return {"nodes": [], "edges": [], "error": "Graph extraction failed — not enough memory data"}

graph_service = GraphService()
