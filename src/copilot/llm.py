"""One small interface over several LLM providers.

Why: the agent loop (agent.py) should not care which company's model it talks to.
This is the "standard model interface" idea from the LangChain overview, written by hand
so you can see what frameworks hide.

Internal message format (provider-neutral):
    {"role": "user", "content": "..."}
    {"role": "assistant", "content": "...", "tool_calls": [ToolCall, ...]}
    {"role": "tool", "tool_call_id": "...", "name": "...", "content": "..."}

Tools are described once, provider-neutral:
    {"name": "...", "description": "...", "parameters": <JSON schema>}
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Callable

from .config import Settings


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0


class LLM:
    """Base class. Subclasses implement `chat`."""

    model: str

    def chat(self, messages: list[dict], system: str = "", tools: list[dict] | None = None,
             max_tokens: int = 1500, temperature: float | None = None) -> LLMResponse:
        raise NotImplementedError

    def complete(self, prompt: str, system: str = "", max_tokens: int = 800) -> str:
        """Convenience: one user message in, text out."""
        return self.chat([{"role": "user", "content": prompt}], system=system, max_tokens=max_tokens).text

    def complete_json(self, prompt: str, system: str = "", max_tokens: int = 800) -> Any:
        """Ask for JSON and parse it (tolerates ```json fences)."""
        text = self.complete(prompt, system=system, max_tokens=max_tokens).strip()
        if text.startswith("```"):
            text = text.strip("`")
            text = text[text.find("\n") + 1:] if "\n" in text else text
        start = min([i for i in (text.find("{"), text.find("[")) if i != -1], default=0)
        end = max(text.rfind("}"), text.rfind("]"))
        return json.loads(text[start:end + 1])


# --------------------------------------------------------------------------- Anthropic
class AnthropicLLM(LLM):
    def __init__(self, model: str):
        import anthropic

        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        self.model = model

    def chat(self, messages, system="", tools=None, max_tokens=1500, temperature=None):
        api_messages = []
        for m in messages:
            if m["role"] == "user":
                api_messages.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                blocks: list[dict] = []
                if m.get("content"):
                    blocks.append({"type": "text", "text": m["content"]})
                for tc in m.get("tool_calls", []):
                    blocks.append({"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.arguments})
                api_messages.append({"role": "assistant", "content": blocks})
            elif m["role"] == "tool":
                block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
                # Anthropic wants all tool results of one turn inside ONE user message
                if api_messages and api_messages[-1]["role"] == "user" and isinstance(api_messages[-1]["content"], list):
                    api_messages[-1]["content"].append(block)
                else:
                    api_messages.append({"role": "user", "content": [block]})
        kwargs: dict[str, Any] = dict(model=self.model, max_tokens=max_tokens, messages=api_messages)
        if temperature is not None:  # some newer models only accept the default
            kwargs["temperature"] = temperature
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = [{"name": t["name"], "description": t["description"],
                                "input_schema": t["parameters"]} for t in tools]
        resp = self.client.messages.create(**kwargs)
        text = "".join(b.text for b in resp.content if b.type == "text")
        calls = [ToolCall(b.id, b.name, dict(b.input)) for b in resp.content if b.type == "tool_use"]
        return LLMResponse(text, calls, resp.usage.input_tokens, resp.usage.output_tokens)


# --------------------------------------------------------------------------- OpenAI / Azure OpenAI
class OpenAILLM(LLM):
    def __init__(self, model: str, azure: bool = False):
        if azure:
            from openai import AzureOpenAI

            self.client = AzureOpenAI(  # reads AZURE_OPENAI_API_KEY
                azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
                api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
            )
        else:
            from openai import OpenAI

            self.client = OpenAI()  # reads OPENAI_API_KEY
        self.model = model

    def chat(self, messages, system="", tools=None, max_tokens=1500, temperature=None):
        api_messages: list[dict] = [{"role": "system", "content": system}] if system else []
        for m in messages:
            if m["role"] == "assistant":
                msg: dict[str, Any] = {"role": "assistant", "content": m.get("content") or None}
                if m.get("tool_calls"):
                    msg["tool_calls"] = [{"id": tc.id, "type": "function",
                                          "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)}}
                                         for tc in m["tool_calls"]]
                api_messages.append(msg)
            elif m["role"] == "tool":
                api_messages.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
            else:
                api_messages.append({"role": "user", "content": m["content"]})
        # newer OpenAI models use max_completion_tokens and reject non-default temperature
        kwargs: dict[str, Any] = dict(model=self.model, messages=api_messages, max_completion_tokens=max_tokens)
        if temperature is not None:
            kwargs["temperature"] = temperature
        if tools:
            kwargs["tools"] = [{"type": "function", "function": t} for t in tools]
        resp = self.client.chat.completions.create(**kwargs)
        choice = resp.choices[0].message
        calls = [ToolCall(tc.id, tc.function.name, json.loads(tc.function.arguments or "{}"))
                 for tc in (choice.tool_calls or [])]
        usage = resp.usage
        return LLMResponse(choice.content or "", calls,
                           getattr(usage, "prompt_tokens", 0), getattr(usage, "completion_tokens", 0))


# --------------------------------------------------------------------------- Fake (offline tests)
class FakeLLM(LLM):
    """A scripted model for tests: pass a function that maps (messages, tools) -> LLMResponse."""

    def __init__(self, script: Callable[[list[dict], list[dict] | None, str], LLMResponse] | None = None):
        self.model = "fake"
        self.script = script or (lambda messages, tools, system: LLMResponse("ok"))
        self.calls: list[list[dict]] = []

    def chat(self, messages, system="", tools=None, max_tokens=1500, temperature=None):
        self.calls.append(list(messages))
        return self.script(messages, tools, system)


def make_llm(settings: Settings, small: bool = False) -> LLM:
    model = settings.small_model if small else settings.model
    if settings.provider == "anthropic":
        return AnthropicLLM(model)
    if settings.provider == "openai":
        return OpenAILLM(model)
    if settings.provider == "azure":
        return OpenAILLM(model, azure=True)
    if settings.provider == "fake":
        return FakeLLM()
    raise ValueError(f"Unknown LLM_PROVIDER: {settings.provider}")
