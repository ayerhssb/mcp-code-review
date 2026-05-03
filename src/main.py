"""FastAPI entry point with web UI."""
import logging
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware

from src.config import settings
from src.models import ReviewRequest, FinalReview


logging.basicConfig(
    level=settings.log_level,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

app = FastAPI(
    title="Multi-Agent Code Review Bot",
    description="Specialized agents collaborate via MCP to review GitHub PRs",
    version="0.3.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
_orchestrator = None


def get_orchestrator():
    """Lazy-init so the app starts even if API keys aren't set yet."""
    global _orchestrator
    if _orchestrator is None:
        from src.orchestrator import Orchestrator
        _orchestrator = Orchestrator()
    return _orchestrator


@app.get("/")
async def root():
    index = STATIC_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"service": "mcp-code-reviewer", "version": "0.3.0"}


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "default_provider": settings.llm_provider,
        "critic_enabled": settings.enable_critic,
        "providers_configured": {
            "anthropic": bool(settings.anthropic_api_key),
            "groq": bool(settings.groq_api_key),
            "gemini": bool(settings.gemini_api_key),
            "ollama": True,  # No key needed
        },
    }


@app.post("/review", response_model=FinalReview)
async def review(request: ReviewRequest):
    if not (request.pr_url or request.diff or request.files):
        raise HTTPException(
            status_code=400,
            detail="Provide one of: pr_url, diff, or files",
        )
    try:
        orch = get_orchestrator()
        return await orch.review(request)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logging.exception("Review failed")
        raise HTTPException(status_code=500, detail=f"Internal error: {e}")
