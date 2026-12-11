"""Plug a real model in as the judge.

The toolkit itself has no vendor dependency: ``LLMJudge`` only needs a
``complete(prompt) -> str`` function. Two ready-made factories are below.

Hosted model through the Anthropic SDK::

    pip install anthropic
    export ANTHROPIC_API_KEY=...
    export RAGTK_JUDGE_MODEL=<model id from your provider's docs>
    ragtk evaluate --dataset examples/data/dataset.jsonl \
        --run examples/data/run_baseline.jsonl \
        --judge examples.llm_judge_example:make_anthropic_judge

Local model through Ollama (no API key, stdlib only)::

    export RAGTK_OLLAMA_MODEL=llama3.1
    ragtk calibrate --labels examples/data/claim_labels.jsonl \
        --judge examples.llm_judge_example:make_ollama_judge

Always run ``ragtk calibrate`` with a new judge before trusting its numbers.
"""

from __future__ import annotations

import json
import os
import urllib.request

from ragtk import LLMJudge


def make_anthropic_judge() -> LLMJudge:
    import anthropic  # optional dependency, imported only when used

    model = os.environ["RAGTK_JUDGE_MODEL"]
    client = anthropic.Anthropic()

    def complete(prompt: str) -> str:
        message = client.messages.create(
            model=model,
            max_tokens=300,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in message.content if block.type == "text")

    return LLMJudge(complete, name=f"anthropic:{model}")


def make_ollama_judge() -> LLMJudge:
    model = os.environ.get("RAGTK_OLLAMA_MODEL", "llama3.1")
    url = os.environ.get("RAGTK_OLLAMA_URL", "http://localhost:11434/api/generate")

    def complete(prompt: str) -> str:
        body = json.dumps({"model": model, "prompt": prompt, "stream": False,
                           "format": "json", "options": {"temperature": 0}}).encode()
        request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.loads(response.read())["response"]

    return LLMJudge(complete, name=f"ollama:{model}")
