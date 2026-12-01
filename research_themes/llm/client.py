"""Shared OpenAI-compatible client factory.

Honors the config's llm section (base_url + api_key_env), so every LLM stage
(refinement, theme discovery, classification, keywords) can point at OpenAI,
Ollama (llama/qwen locally), or any OpenAI-compatible server by config alone.
"""

import os


def make_client(llm_cfg=None):
    from openai import OpenAI

    llm_cfg = llm_cfg or {}
    api_key = os.environ.get(llm_cfg.get("api_key_env", "OPENAI_API_KEY"))
    base_url = llm_cfg.get("base_url")
    return OpenAI(
        api_key=api_key or "not-needed",
        **({"base_url": base_url} if base_url else {}),
    )
