import json
import os
import re
from typing import Any, Dict
import pathlib

import httpx
from dotenv import load_dotenv

load_dotenv()
_PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent


class LLMError(Exception): ...


class OpenRouterLLM:
    def __init__(self, cfg: Dict[str, Any]):
        load_dotenv(_PROJECT_ROOT / ".env", override=True)

        self.base = cfg.get("base_url", "https://openrouter.ai/api/v1")
        self.model = cfg.get("model", "deepseek/deepseek-chat-v3.1")
        self.temperature = cfg.get("temperature", 0)
        self.max_output_tokens = cfg.get("max_output_tokens", 512)
        self.timeout = cfg.get("timeout_sec", 30)

        api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            raise LLMError(
                "OPENROUTER_API_KEY is missing or empty. "
                "Check your .env file and ensure it is in the working directory."
            )

        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        for k, v in (cfg.get("headers") or {}).items():
            if isinstance(v, str) and v.startswith("${") and v.endswith("}"):
                v = os.getenv(v[2:-1], "").strip()
            if v:
                self.headers[k] = v
        self.url = f"{self.base}/chat/completions"

    @staticmethod
    def _try_repair_json(raw: str) -> str:
        """Try to fix common malformed JSON from LLMs."""
        raw = raw.strip().replace("<｜begin▁of▁sentence｜>", "").strip()

        json_match = re.search(r"\{[\s\S]*\}", raw)
        if json_match:
            raw = json_match.group(0)

        # Remove markdown code fences (```json ... ``` or ``` ... ```)
        raw = re.sub(r"^```(?:json)?\s*\n?", "", raw, flags=re.MULTILINE)
        raw = re.sub(r"\n?```\s*$", "", raw, flags=re.MULTILINE)
        raw = raw.strip()

        if not raw:
            return "{}"

        # Close unbalanced braces
        open_braces = raw.count("{")
        close_braces = raw.count("}")
        if open_braces > close_braces:
            raw += "}" * (open_braces - close_braces)

        # Move needs_clarification out of slots if misplaced
        raw = re.sub(
            r'("hitl":\s*\{[^}]*\}),\s*"needs_clarification"',
            r'\1}, "needs_clarification"',
            raw,
        )

        # Remove extra trailing braces
        raw = re.sub(r"(\}\s*)+$", "}", raw)

        return raw

    @staticmethod
    def _safe_json_loads(s: str) -> Dict[str, Any]:
        try:
            return json.loads(s)
        except json.JSONDecodeError as e:
            repaired = OpenRouterLLM._try_repair_json(s)
            try:
                return json.loads(repaired)
            except json.JSONDecodeError:
                raise LLMError(f"Failed to parse JSON after repair: {e}\nraw={s}")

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
        message = data["choices"][0]["message"]
        raw = message.get("content") or message.get("reasoning") or ""
        return self._safe_json_loads(raw)


def build_llm(cfg: Dict[str, Any]) -> OpenRouterLLM:
    # TODO: We can add a Google Gemini direct client later if needed
    return OpenRouterLLM(cfg)
