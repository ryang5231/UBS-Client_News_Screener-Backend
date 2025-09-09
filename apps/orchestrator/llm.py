import json
import os
from typing import Any, Dict

import httpx
from dotenv import load_dotenv

load_dotenv()  # load .env at import time


class LLMError(Exception): ...


class OpenRouterLLM:
    def __init__(self, cfg: Dict[str, Any]):
        self.base = cfg.get("base_url", "https://openrouter.ai/api/v1")
        self.model = cfg.get("model", "google/gemini-1.5-flash")
        self.temperature = cfg.get("temperature", 0)
        self.max_output_tokens = cfg.get("max_output_tokens", 512)
        self.timeout = cfg.get("timeout_sec", 30)
        self.headers = {
            "Authorization": f"Bearer {os.getenv('OPENROUTER_API_KEY','')}",
            "Content-Type": "application/json",
        }
        # Add optional attribution headers from .env (may be empty)
        for k, v in (cfg.get("headers") or {}).items():
            if isinstance(v, str) and v.startswith("${") and v.endswith("}"):
                env_name = v[2:-1]
                v = os.getenv(env_name, "")
            if v:
                self.headers[k] = v
        if (
            not self.headers["Authorization"].endswith((")"))
            and " " not in self.headers["Authorization"]
        ):
            pass  # no-op
        if not os.getenv("OPENROUTER_API_KEY"):
            raise LLMError("OPENROUTER_API_KEY missing in .env")
        self.url = f"{self.base}/chat/completions"

    def chat_json(self, system: str, user: str) -> Dict[str, Any]:
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_output_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "response_format": {"type": "json_object"},
        }
        with httpx.Client(timeout=self.timeout) as client:
            r = client.post(self.url, headers=self.headers, json=payload)
        if r.status_code >= 400:
            raise LLMError(f"OpenRouter error {r.status_code}: {r.text}")
        data = r.json()
        try:
            text = data["choices"][0]["message"]["content"]
            return json.loads(text)
        except Exception as e:
            raise LLMError(f"Failed to parse JSON: {e}; raw={data}")


class GoogleGeminiLLM:
    # Optional: direct Gemini if you change llm.yaml provider to 'google'
    def __init__(self, cfg: Dict[str, Any]):
        self.base = cfg.get(
            "base_url", "https://generativelanguage.googleapis.com/v1beta"
        )
        self.model = cfg.get("model", "gemini-1.5-pro")
        self.temperature = cfg.get("temperature", 0)
        self.max_output_tokens = cfg.get("max_output_tokens", 512)
        self.timeout = cfg.get("timeout_sec", 30)
        self.key = os.getenv("GOOGLE_API_KEY")
        if not self.key:
            raise LLMError("GOOGLE_API_KEY missing in .env")

    def chat_json(self, system: str, user: str) -> Dict[str, Any]:
        url = f"{self.base}/models/{self.model}:generateContent?key={self.key}"
        with httpx.Client(timeout=self.timeout) as client:
            r = client.post(
                url,
                json={
                    "contents": [
                        {"role": "user", "parts": [{"text": system + "\n\n" + user}]}
                    ],
                    "generationConfig": {
                        "temperature": self.temperature,
                        "maxOutputTokens": self.max_output_tokens,
                    },
                },
            )
        if r.status_code >= 400:
            raise LLMError(f"Gemini error {r.status_code}: {r.text}")
        data = r.json()
        try:
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(text)
        except Exception as e:
            raise LLMError(f"Failed to parse JSON: {e}; raw={data}")


def build_llm(cfg: Dict[str, Any]):
    provider = (cfg.get("provider") or "openrouter").lower()
    if provider == "openrouter":
        return OpenRouterLLM(cfg)
    if provider == "google":
        return GoogleGeminiLLM(cfg)
    raise LLMError(f"Unsupported provider: {provider}")
