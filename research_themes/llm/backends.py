"""Chat-completion backends for the per-document LLM stages.

One interface, four ways to run it:

- "openai"       : any OpenAI-compatible HTTP API, one live request per
                   document. That covers OpenAI itself, Ollama serving
                   llama/qwen locally (base_url http://localhost:11434/v1),
                   and a vLLM server on a rented GPU. Model choice comes
                   from the config, so switching is a config edit.
- "openai_batch" : OpenAI's Batch API. Half the price of live requests,
                   results within 24 hours, nothing to keep running in the
                   meantime. Each call to generate() is one batch; the batch
                   id is written to disk so an interrupted run picks the
                   same batch back up instead of paying for it twice.
- "vllm"         : in-process vLLM (Linux + NVIDIA GPU only; what the Colab
                   notebooks use). Imported lazily so the dependency is
                   optional.
- Colab          : the notebooks in notebooks/ remain the manual free-GPU
                   variant of the exact same prompts.

The backend can be set once under llm: or per stage, so classification can
go through the Batch API while keywords run on a local GPU.

Usage:
    backend = make_backend(llm_cfg, stage_cfg, state_dir=...)
    replies = backend.generate(list_of_message_lists)   # -> list[str]
"""

import hashlib
import json
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor


def _request_body(model, messages, max_tokens, temperature=None,
                  reasoning_effort=None):
    """One chat-completions request body, shared by the live and batch paths."""
    body = {
        "model": model,
        "messages": messages,
        "max_completion_tokens": max_tokens,
    }
    # None means "don't send the parameter": reasoning models such as
    # GPT-5.6 Luna reject any temperature other than their default.
    if temperature is not None:
        body["temperature"] = temperature
    # Only reasoning models accept this; leave it out otherwise.
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    return body


class OpenAICompatBackend:
    """Talks to any OpenAI-compatible chat-completions endpoint."""

    MAX_RETRIES = 5

    def __init__(self, model, base_url=None, api_key=None, max_tokens=64,
                 workers=8, temperature=None, reasoning_effort=None):
        from openai import OpenAI

        self.client = OpenAI(
            api_key=api_key or "not-needed",
            **({"base_url": base_url} if base_url else {}),
        )
        self.model = model
        self.max_tokens = max_tokens
        self.workers = workers
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort

    def _one(self, messages):
        delay = 5
        for attempt in range(self.MAX_RETRIES):
            try:
                request = _request_body(self.model, messages, self.max_tokens,
                                        self.temperature, self.reasoning_effort)
                resp = self.client.chat.completions.create(**request)
                return resp.choices[0].message.content or ""
            except Exception as e:
                if attempt == self.MAX_RETRIES - 1:
                    print(f"Giving up after {self.MAX_RETRIES} attempts: {e}")
                    return ""
                time.sleep(delay)
                delay = min(delay * 2, 120)

    def generate(self, batches_of_messages):
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return list(pool.map(self._one, batches_of_messages))


class OpenAIBatchBackend:
    """OpenAI Batch API: upload a JSONL of requests, wait, collect.

    Failure handling, in order:
    - API calls (upload, create, poll, download) retry with backoff.
    - Requests the batch reports as failed, or that never come back (an
      expired batch returns what finished), are resubmitted as a smaller
      follow-up batch, up to MAX_ROUNDS batches per generate() call.
    - Anything still missing after that comes back as "", which the stage
      parsers already treat as "no answer".
    - The ids of every batch submitted for a given input are written to
      state_dir before polling starts. If the process dies while a batch
      is in flight, the next run with the same input finds the file and
      resumes polling that batch rather than submitting (and paying for)
      it again.
    """

    MAX_ROUNDS = 3
    POLL_SECONDS = 60
    MAX_API_RETRIES = 6
    TERMINAL = {"completed", "failed", "expired", "cancelled"}

    def __init__(self, model, api_key=None, max_tokens=64, state_dir=None,
                 temperature=None, reasoning_effort=None):
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort
        self.state_dir = state_dir or os.path.join(tempfile.gettempdir(), "openai_batch_state")
        os.makedirs(self.state_dir, exist_ok=True)

    # -- small helpers -------------------------------------------------

    def _api(self, fn, *args, **kwargs):
        """Call an API function, retrying transient failures with backoff."""
        delay = 5
        for attempt in range(self.MAX_API_RETRIES):
            try:
                return fn(*args, **kwargs)
            except Exception as e:
                if attempt == self.MAX_API_RETRIES - 1:
                    raise
                print(f"  API call failed ({e}); retrying in {delay}s")
                time.sleep(delay)
                delay = min(delay * 2, 120)

    def _lines(self, ids, batches_of_messages):
        for i in ids:
            body = _request_body(self.model, batches_of_messages[i], self.max_tokens,
                                 self.temperature, self.reasoning_effort)
            yield json.dumps({"custom_id": str(i), "method": "POST",
                              "url": "/v1/chat/completions", "body": body})

    def _submit(self, ids, batches_of_messages):
        """Upload one JSONL for the given request indexes; return the batch id."""
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False,
                                         encoding="utf-8") as f:
            for line in self._lines(ids, batches_of_messages):
                f.write(line + "\n")
            path = f.name
        try:
            with open(path, "rb") as fh:
                uploaded = self._api(self.client.files.create, file=fh, purpose="batch")
            batch = self._api(self.client.batches.create,
                              input_file_id=uploaded.id,
                              endpoint="/v1/chat/completions",
                              completion_window="24h")
        finally:
            os.remove(path)
        print(f"  submitted batch {batch.id} with {len(ids)} requests")
        return batch.id

    def _wait(self, batch_id):
        """Poll until the batch reaches a terminal state; return the batch."""
        last = None
        while True:
            batch = self._api(self.client.batches.retrieve, batch_id)
            counts = batch.request_counts
            status = f"{batch.status} {counts.completed}/{counts.total} done, {counts.failed} failed"
            if status != last:
                print(f"  batch {batch_id}: {status}")
                last = status
            if batch.status in self.TERMINAL:
                return batch
            time.sleep(self.POLL_SECONDS)

    def _collect(self, batch):
        """Map custom_id -> reply text for every request that succeeded."""
        results = {}
        if not batch.output_file_id:
            return results
        text = self._api(self.client.files.content, batch.output_file_id).text
        for line in text.splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            resp = rec.get("response") or {}
            if rec.get("error") or resp.get("status_code") != 200:
                continue
            try:
                content = resp["body"]["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError):
                continue
            results[int(rec["custom_id"])] = content or ""
        return results

    # -- the one public method ---------------------------------------

    def generate(self, batches_of_messages):
        n = len(batches_of_messages)
        if n == 0:
            return []

        # The state file is keyed by the input itself, so a rerun of the same
        # chunk finds its own batches and a different chunk never collides.
        key = hashlib.sha1(
            "\n".join(self._lines(range(n), batches_of_messages)).encode("utf-8")
        ).hexdigest()[:16]
        state_path = os.path.join(self.state_dir, f"{key}.json")
        state = {"batch_ids": []}
        if os.path.exists(state_path):
            with open(state_path, encoding="utf-8") as f:
                state = json.load(f)
            print(f"  resuming: {len(state['batch_ids'])} batch(es) already submitted for this input")

        results = {}
        for batch_id in state["batch_ids"]:
            results.update(self._collect(self._wait(batch_id)))

        remaining = [i for i in range(n) if i not in results]
        while remaining and len(state["batch_ids"]) < self.MAX_ROUNDS:
            if state["batch_ids"]:
                print(f"  {len(remaining)} request(s) missing or failed; resubmitting")
            batch_id = self._submit(remaining, batches_of_messages)
            state["batch_ids"].append(batch_id)
            with open(state_path, "w", encoding="utf-8") as f:
                json.dump(state, f)
            results.update(self._collect(self._wait(batch_id)))
            remaining = [i for i in range(n) if i not in results]

        if remaining:
            print(f"  WARNING: {len(remaining)} request(s) still failed after "
                  f"{self.MAX_ROUNDS} batches; returning empty replies for them")
        os.remove(state_path)
        return [results.get(i, "") for i in range(n)]


class VllmBackend:
    """In-process vLLM (Linux GPU). Mirrors the Colab notebooks."""

    def __init__(self, model, max_tokens=64, temperature=0.0,
                 max_model_len=8192, enable_thinking=False):
        from vllm import LLM, SamplingParams
        from transformers import AutoTokenizer

        # max_model_len must fit the whole prompt: the taxonomy block (21
        # categories with descriptions) plus a trimmed abstract runs to
        # roughly 2k tokens, so the old 2048 default truncated real work.
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.llm = LLM(model=model, max_model_len=max_model_len,
                       trust_remote_code=True, enforce_eager=True)
        self.params = SamplingParams(temperature=temperature,
                                     max_tokens=max_tokens)
        # Reasoning models (Qwen3 and similar) emit a <think> block before
        # the answer unless the chat template is told not to. That block
        # eats the token budget and can break JSON parsing, so it is off
        # by default. Templates that do not accept the flag ignore it.
        self.enable_thinking = enable_thinking

    def generate(self, batches_of_messages):
        prompts = []
        for messages in batches_of_messages:
            try:
                text = self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True,
                    enable_thinking=self.enable_thinking)
            except TypeError:
                # Older/other templates do not take enable_thinking.
                text = self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True)
            prompts.append(text)
        outputs = self.llm.generate(prompts, self.params)
        return [o.outputs[0].text for o in outputs]


def make_backend(llm_cfg, stage_cfg, state_dir=None):
    """Build a backend from the config's llm section + one stage section.

    A stage may name its own backend; otherwise the top-level one applies.
    state_dir is where the batch backend records in-flight batch ids so an
    interrupted run can resume them.
    """
    name = stage_cfg.get("backend", llm_cfg.get("backend", "openai"))
    model = stage_cfg["model"]
    max_tokens = stage_cfg.get("max_tokens", 64)
    api_key_env = llm_cfg.get("api_key_env", "OPENAI_API_KEY")
    common = {
        "temperature": stage_cfg.get("temperature"),
        "reasoning_effort": stage_cfg.get("reasoning_effort"),
    }

    if name == "openai":
        return OpenAICompatBackend(
            model=model,
            base_url=llm_cfg.get("base_url"),
            api_key=os.environ.get(api_key_env),
            max_tokens=max_tokens,
            workers=llm_cfg.get("workers", 8),
            **common,
        )
    if name == "openai_batch":
        return OpenAIBatchBackend(
            model=model,
            api_key=os.environ.get(api_key_env),
            max_tokens=max_tokens,
            state_dir=state_dir,
            **common,
        )
    if name == "vllm":
        # Reasoning models (Qwen3) answer differently with their thinking
        # step on. It is off by default because the extra text can break
        # JSON parsing, but quality may be much better with it enabled, so
        # the stage config can turn it back on.
        return VllmBackend(
            model=model,
            max_tokens=max_tokens,
            temperature=stage_cfg.get("temperature", 0.0),
            enable_thinking=stage_cfg.get("enable_thinking", False),
            max_model_len=stage_cfg.get("max_model_len", 8192),
        )
    raise ValueError(
        f"Unknown llm backend {name!r}. Use 'openai' (any OpenAI-compatible "
        f"endpoint, incl. Ollama/vLLM servers), 'openai_batch' (OpenAI Batch "
        f"API), or 'vllm' (in-process, GPU), or run the Colab notebooks manually."
    )
