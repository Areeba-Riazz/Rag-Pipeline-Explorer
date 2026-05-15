"""
LLM answer generation from (query, retrieved context).
Do not change this module's location in the project.

Supports Google Gemini and Groq (free tiers).
"""

import os
import time
from typing import List, Optional

from dotenv import load_dotenv

# Load .env from project root
load_dotenv()


# ---------------------------------------------------------------------------
# Provider detection
# ---------------------------------------------------------------------------

def _get_provider() -> str:
    """Auto-detect which LLM provider to use based on available keys."""
    import yaml
    from pathlib import Path
    cfg_path = Path(__file__).resolve().parent.parent / "config" / "config.yaml"
    if cfg_path.exists():
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        provider = cfg.get("llm_provider", "").lower()
        if provider:
            return provider
    # Fallback: check which keys are available
    if os.getenv("GROQ_API_KEY") and os.getenv("GROQ_API_KEY") != "your_groq_api_key_here":
        return "groq"
    return "gemini"


# ---------------------------------------------------------------------------
# Groq client (lazy init)
# ---------------------------------------------------------------------------
_groq_client = None


def _get_groq_client():
    global _groq_client
    if _groq_client is None:
        from groq import Groq
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key or api_key == "your_groq_api_key_here":
            raise RuntimeError("GROQ_API_KEY not set. Add it to .env")
        _groq_client = Groq(api_key=api_key)
    return _groq_client


# ---------------------------------------------------------------------------
# Gemini client (lazy init)
# ---------------------------------------------------------------------------
_gemini_client = None


def _get_gemini_client():
    global _gemini_client
    if _gemini_client is None:
        from google import genai
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key or api_key == "your_gemini_api_key_here":
            raise RuntimeError("GEMINI_API_KEY not set. Add it to .env")
        _gemini_client = genai.Client(api_key=api_key)
    return _gemini_client


# ---------------------------------------------------------------------------
# Rate limiting + retry helpers
# ---------------------------------------------------------------------------
_last_call_time = 0.0
MIN_CALL_INTERVAL = 2.0  # seconds between API calls
MAX_RETRIES = 5
INITIAL_BACKOFF = 10.0  # seconds


def _rate_limit():
    """Simple rate limiter."""
    global _last_call_time
    now = time.time()
    elapsed = now - _last_call_time
    if elapsed < MIN_CALL_INTERVAL:
        time.sleep(MIN_CALL_INTERVAL - elapsed)
    _last_call_time = time.time()


def _call_with_retry(fn, *args, **kwargs):
    """Call fn with automatic retry on rate-limit errors."""
    for attempt in range(MAX_RETRIES + 1):
        try:
            _rate_limit()
            return fn(*args, **kwargs)
        except Exception as e:
            err_str = str(e).lower()
            if ("429" in err_str or "resource_exhausted" in err_str
                or "quota" in err_str or "rate_limit" in err_str
                or "rate limit" in err_str) and attempt < MAX_RETRIES:
                wait = INITIAL_BACKOFF * (2 ** attempt)
                print(f"  [rate-limit] Retry {attempt+1}/{MAX_RETRIES} in {wait:.0f}s …")
                time.sleep(wait)
            else:
                raise


# ---------------------------------------------------------------------------
# Groq generation helpers
# ---------------------------------------------------------------------------

GROQ_MODEL_MAP = {
    "gemini-2.0-flash": "llama-3.3-70b-versatile",
    "gemini-1.5-flash": "llama-3.3-70b-versatile",
    "llama-3.1-70b-versatile": "llama-3.3-70b-versatile",
    "llama-3.3-70b-versatile": "llama-3.3-70b-versatile",
}


def _groq_generate(messages: list, model: str, temperature: float, max_tokens: int) -> str:
    """Call Groq chat completion."""
    client = _get_groq_client()
    groq_model = GROQ_MODEL_MAP.get(model, "llama-3.3-70b-versatile")

    def _do_call():
        return client.chat.completions.create(
            model=groq_model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    response = _call_with_retry(_do_call)
    return response.choices[0].message.content.strip() if response.choices else ""


# ---------------------------------------------------------------------------
# Gemini generation helpers
# ---------------------------------------------------------------------------

def _gemini_generate(contents: str, model: str, temperature: float,
                     max_tokens: int, system_instruction: str = None) -> str:
    """Call Gemini generate_content."""
    client = _get_gemini_client()

    config = {
        "temperature": temperature,
        "max_output_tokens": max_tokens,
    }
    if system_instruction:
        config["system_instruction"] = system_instruction

    def _do_call():
        return client.models.generate_content(
            model=model, contents=contents, config=config,
        )

    response = _call_with_retry(_do_call)
    return response.text.strip() if response.text else ""


# ---------------------------------------------------------------------------
# Core generation function
# ---------------------------------------------------------------------------

def generate(
    query: str,
    context_chunks: List[str],
    model: str = "gemini-2.0-flash",
    system_prompt: Optional[str] = None,
) -> str:
    """
    Generate an answer given a query and retrieved context chunks.
    Uses Groq or Gemini based on config/env.
    """
    if system_prompt is None:
        system_prompt = (
            "You are a factual QA assistant. Answer the question based ONLY on "
            "the provided context passages. If the context does not contain the "
            "answer, say 'I don't know.' Keep your answer concise — ideally a "
            "single sentence or a short phrase."
        )

    # Build context string
    context_str = ""
    for i, chunk in enumerate(context_chunks, 1):
        context_str += f"[Passage {i}]:\n{chunk}\n\n"

    user_message = (
        f"Context:\n{context_str}\n"
        f"Question: {query}\n\n"
        f"Answer:"
    )

    provider = _get_provider()

    if provider == "groq":
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]
        return _groq_generate(messages, model, temperature=0.0, max_tokens=256)
    else:
        return _gemini_generate(user_message, model, temperature=0.0,
                                max_tokens=256, system_instruction=system_prompt)


def generate_raw(
    prompt: str,
    model: str = "gemini-2.0-flash",
    temperature: float = 0.7,
    max_tokens: int = 512,
) -> str:
    """
    Raw LLM call — no context/question formatting.
    Used by pipelines that need custom prompts (e.g. HyDE hypothesis,
    RAG Fusion query variants, CRAG confidence judge).
    """
    provider = _get_provider()

    if provider == "groq":
        messages = [{"role": "user", "content": prompt}]
        return _groq_generate(messages, model, temperature=temperature, max_tokens=max_tokens)
    else:
        return _gemini_generate(prompt, model, temperature=temperature, max_tokens=max_tokens)
