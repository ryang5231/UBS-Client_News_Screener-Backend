import json
import os
from typing import Any, Dict

import httpx
from dotenv import load_dotenv

load_dotenv()


class LLMError(Exception): ...


class OpenRouterLLM:
    def __init__(self, cfg: Dict[str, Any]):
        self.base = cfg.get("base_url", "https://openrouter.ai/api/v1")
        self.model = cfg.get("model", "deepseek/deepseek-chat-v3.1:free")
        self.temperature = cfg.get("temperature", 0)
        self.max_output_tokens = cfg.get("max_output_tokens", 512)
        self.timeout = cfg.get("timeout_sec", 30)
        self.headers = {
            "Authorization": f"Bearer {os.getenv('OPENROUTER_API_KEY', '')}",
            "Content-Type": "application/json",
        }
        for k, v in (cfg.get("headers") or {}).items():
            if isinstance(v, str) and v.startswith("${") and v.endswith("}"):
                v = os.getenv(v[2:-1], "")
            if v:
                self.headers[k] = v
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


def build_llm(cfg: Dict[str, Any]) -> OpenRouterLLM:
    # TODO: We can add a Google Gemini direct client later if needed
    return OpenRouterLLM(cfg)
