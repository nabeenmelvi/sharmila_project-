"""Single place for model settings and LLM calls (Ollama). Every system uses this."""
import json
import os
import re
import time
from typing import Any, Optional

import requests

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
GEN_MODEL = os.getenv("GEN_MODEL", "llama3.1:8b")      # generator for M1-M6 (keep fixed!)
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "qwen2.5:7b")   # different family, used only for judging
TEMPERATURE = 0.0
SEED = 42
NUM_CTX = 4096


def generate(prompt: str, system: Optional[str] = None, model: Optional[str] = None,
             max_tokens: int = 400, json_mode: bool = False, retries: int = 3) -> str:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    payload = {
        "model": model or GEN_MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": TEMPERATURE, "seed": SEED,
                    "num_ctx": NUM_CTX, "num_predict": max_tokens},
    }
    if json_mode:
        payload["format"] = "json"
    for attempt in range(1, retries + 1):
        try:
            r = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=300)
            r.raise_for_status()
            return r.json()["message"]["content"].strip()
        except Exception:
            if attempt == retries:
                raise
            time.sleep(2 * attempt)
    return ""


def parse_json(text: str) -> Any:
    """Parse JSON from model output, tolerating extra text. Returns None on failure."""
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"(\{.*\}|\[.*\])", text, flags=re.S)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            return None
    return None

