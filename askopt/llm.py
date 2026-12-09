"""LLM backends behind one tiny interface: complete(system, messages) -> text.

* AnthropicLLM   Anthropic models via the official SDK (needs ANTHROPIC_API_KEY)
* OpenAILLM      OpenAI chat models                  (needs OPENAI_API_KEY)
* LangChainLLM   the same models through LangChain   (pip install langchain-anthropic / langchain-openai)
* CachedLLM      wraps any backend and stores every reply on disk, so a benchmark run can be
                 repeated, inspected or re-scored for free, and results are reproducible.
* ScriptedLLM    returns canned replies (tests and offline demos).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from .config import CACHE_DIR, DEFAULT_MODELS


class LLM:
    name = "llm"

    def complete(self, system: str, messages: list[dict]) -> str:
        raise NotImplementedError


class AnthropicLLM(LLM):
    def __init__(self, model: str | None = None, max_tokens: int = 2000, temperature: float = 0.0):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = model or DEFAULT_MODELS["anthropic"]
        if not self.model:
            raise ValueError("Choose an Anthropic model with --model or the ASKOPT_ANTHROPIC_MODEL variable.")
        self.max_tokens, self.temperature = max_tokens, temperature
        self.name = f"anthropic:{self.model}"

    def complete(self, system, messages):
        r = self.client.messages.create(model=self.model, system=system, messages=messages,
                                        max_tokens=self.max_tokens, temperature=self.temperature)
        return "".join(b.text for b in r.content if getattr(b, "type", "") == "text")


class OpenAILLM(LLM):
    def __init__(self, model: str | None = None, max_tokens: int = 2000, temperature: float = 0.0):
        import openai
        self.client = openai.OpenAI()
        self.model = model or DEFAULT_MODELS["openai"]
        self.max_tokens, self.temperature = max_tokens, temperature
        self.name = f"openai:{self.model}"

    def complete(self, system, messages):
        r = self.client.chat.completions.create(model=self.model, temperature=self.temperature,
                                                max_tokens=self.max_tokens,
                                                messages=[{"role": "system", "content": system}, *messages])
        return r.choices[0].message.content or ""


class LangChainLLM(LLM):
    """Same models through LangChain chat wrappers (useful if you already run LangChain pipelines)."""

    def __init__(self, provider: str, model: str | None = None, temperature: float = 0.0):
        if provider == "anthropic":
            from langchain_anthropic import ChatAnthropic
            self.chat = ChatAnthropic(model=model or DEFAULT_MODELS["anthropic"], temperature=temperature,
                                      max_tokens=2000)
        else:
            from langchain_openai import ChatOpenAI
            self.chat = ChatOpenAI(model=model or DEFAULT_MODELS["openai"], temperature=temperature)
        self.name = f"langchain-{provider}:{model or DEFAULT_MODELS[provider]}"

    def complete(self, system, messages):
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
        conv = [SystemMessage(content=system)] + [
            HumanMessage(content=m["content"]) if m["role"] == "user" else AIMessage(content=m["content"])
            for m in messages]
        return str(self.chat.invoke(conv).content)


class ScriptedLLM(LLM):
    def __init__(self, replies: list[str] | dict, name: str = "scripted"):
        self.replies, self.calls, self.name = replies, [], name

    def complete(self, system, messages):
        self.calls.append(messages)
        if isinstance(self.replies, dict):              # keyed by a substring of the last user message
            last = messages[-1]["content"]
            for key, reply in self.replies.items():
                if key in last:
                    return reply
            raise KeyError("no scripted reply matches")
        return self.replies[min(len(self.calls), len(self.replies)) - 1]


class CachedLLM(LLM):
    def __init__(self, inner: LLM, cache_dir: Path = CACHE_DIR, retries: int = 4):
        self.inner, self.retries = inner, retries
        self.name = inner.name
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.path = cache_dir / (self.name.replace(":", "_").replace("/", "_") + ".jsonl")
        self.cache = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                rec = json.loads(line)
                self.cache[rec["key"]] = rec["reply"]
        self.hits = self.misses = 0

    def complete(self, system, messages):
        key = hashlib.sha256(json.dumps([self.name, system, messages], sort_keys=True).encode()).hexdigest()
        if key in self.cache:
            self.hits += 1
            return self.cache[key]
        for attempt in range(self.retries):
            try:
                reply = self.inner.complete(system, messages)
                break
            except Exception:                         # noqa: BLE001 - rate limits, timeouts
                if attempt == self.retries - 1:
                    raise
                time.sleep(2 ** attempt * 2)
        self.misses += 1
        self.cache[key] = reply
        with self.path.open("a") as fh:
            fh.write(json.dumps({"key": key, "reply": reply}) + "\n")
        return reply


def make_llm(provider: str, model: str | None = None, backend: str = "sdk", cache: bool = True) -> LLM:
    if backend == "langchain":
        llm = LangChainLLM(provider, model)
    elif provider == "anthropic":
        llm = AnthropicLLM(model)
    elif provider == "openai":
        llm = OpenAILLM(model)
    else:
        raise ValueError(f"unknown provider {provider!r}")
    return CachedLLM(llm) if cache else llm
