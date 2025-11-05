from .config import LLMConfig
import requests


class LLM:
    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg

    def generate(self, system: str, user: str) -> str:
        url = f"{self.cfg.ollama_base_url}/api/chat"
        payload = {
            "model": self.cfg.ollama_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
        }
        resp = requests.post(url, json=payload, timeout=600)
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, dict) and "message" in data and isinstance(data["message"], dict):
            return data["message"].get("content", "")
        return data.get("response", "")

from typing import List, Optional
import requests
from .config import LLMConfig


class LLM:
    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg

    def generate(self, system: str, user: str) -> str:
        url = f"{self.cfg.ollama_base_url}/api/chat"
        payload = {
            "model": self.cfg.ollama_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
        }
        resp = requests.post(url, json=payload, timeout=600)
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, dict) and "message" in data and isinstance(data["message"], dict):
            return data["message"].get("content", "")
        return data.get("response", "")


