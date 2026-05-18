"""
LogicHover — FastAPI Backend Entry Point
CORS uses allow_origin_regex only — never wildcard allow_origins.
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routers import analyze
import uvicorn
import os
from dotenv import load_dotenv

load_dotenv()


@asynccontextmanager
async def lifespan(app):
    """Startup: load FAISS index. Shutdown: nothing to clean up."""
    from services.rag import rag_service
    await rag_service.initialize()
    print("LogicHover backend started successfully")
    print(f"Model: {os.getenv('MODEL_NAME', 'gemini-2.0-flash')}")
    yield


app = FastAPI(title="LogicHover API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^(chrome-extension://[a-p]{32}|https?://.*|null)$",
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

app.include_router(analyze.router, prefix="/api")


@app.get("/")
async def root():
    return {
        "status": "LogicHover API is running",
        "version": "1.0.0",
        "model": os.getenv("MODEL_NAME", "gemini-2.0-flash")
    }


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
