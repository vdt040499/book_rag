"""OpenAI-compatible JSON chat helper with rate-limit retry (Gemini, Groq)."""
import json
import os
import re
import time
from typing import Any, Callable, Dict, Optional

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"


def make_client(base_url: str, api_key_env: str):
    from openai import OpenAI

    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise RuntimeError(f"Missing environment variable {api_key_env}")
    return OpenAI(api_key=api_key, base_url=base_url)


def _is_rate_limit(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(m in text for m in ("429", "rate limit", "rate_limit", "resource_exhausted"))


def _retry_seconds(exc: Exception) -> Optional[float]:
    match = re.search(r"(?:retry|try again) in (\d+(?:\.\d+)?)s", str(exc), re.IGNORECASE)
    return float(match.group(1)) if match else None


def parse_json_object(text: str) -> Dict[str, Any]:
    text = (text or "").strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise ValueError(f"No JSON object in response: {text[:200]}")
        obj = json.loads(match.group(0))
    if not isinstance(obj, dict):
        raise ValueError(f"Expected a JSON object, got: {type(obj).__name__}")
    return obj


def chat_json(
    client,
    model: str,
    prompt: str,
    max_retries: int = 5,
    sleep: Callable[[float], None] = time.sleep,
) -> Dict[str, Any]:
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                response_format={"type": "json_object"},
            )
            return parse_json_object(response.choices[0].message.content)
        except Exception as exc:  # network, 429, malformed JSON
            last_exc = exc
            wait = (_retry_seconds(exc) or 30.0) if _is_rate_limit(exc) else float(2 ** attempt)
            sleep(min(wait, 120.0))
    raise RuntimeError(f"chat_json failed after {max_retries} attempts: {last_exc}") from last_exc
