"""Difficulty score from Clef (prediction/difficulty_prediction_final.md).

Clef is self-hosted on SGLang and queried over /v1/systemone with the evaluated
question (digest 557255af); the state is {issue} only. The score is the raw
expected level, 0 (under 15 minutes) to 3 (over 4 hours).
"""

from __future__ import annotations

import logging
import re

import httpx

log = logging.getLogger(__name__)

# Same wording as augur/predictor/eval/difficulty_jev_direct.py (DIRECT).
QUESTION = {
    "difficulty": {
        "type": "score",
        "instructions": "How long would it take an experienced software engineer who "
                        "has had a few hours to familiarize themselves with `repo` to "
                        "write a patch solving `issue`?",
        "criteria": [
            ("Less than 15 minutes, e.g., a trivial change adding some assertions "
             "to a function."),
            ("15 minutes to 1 hour, e.g., a small change that requires a bit of "
             "thought."),
            ("1 to 4 hours, e.g., substantially rewriting a function or editing "
             "multiple files."),
            ("More than 4 hours, e.g., a very esoteric issue that clearly requires a "
             "substantial amount of research to fix, changing more than 100 lines "
             "of code."),
        ],
    }
}

# Task wrappers used by our clients: bench/run_swebench.py and mini-swe-agent.
_PR_PREFIX = "\nConsider the following PR description:\n"
_ISSUE_TAGS = [re.compile(rf"<{t}>(.*?)</{t}>", re.DOTALL) for t in ("issue", "pr_description")]


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # OpenAI content parts
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


def extract_issue(messages: list[dict]) -> str:
    """The first user message, narrowed to its <issue> or <pr_description> block if any."""
    first = next((_text(m.get("content")) for m in messages if m.get("role") == "user"), "")
    for tag in _ISSUE_TAGS:
        m = tag.search(first)
        if m:
            inner = m.group(1)
            # mini-swe-agent's SWE-bench template wraps the task as
            # "<pr_description>\nConsider the following PR description:\n{task}\n</pr_description>";
            # unwrap it exactly, so the state matches the offline runs (problem_statement).
            if inner.startswith(_PR_PREFIX) and inner.endswith("\n"):
                return inner[len(_PR_PREFIX):-1]
            return inner.strip()
    return first.strip()


class ClefPredictor:
    def __init__(self, url: str, model: str, timeout_s: float, http: httpx.AsyncClient):
        self._url = f"{url.rstrip('/')}/v1/systemone"
        self._model = model
        self._timeout_s = timeout_s
        self._http = http

    async def score(self, issue: str, repo: str | None = None) -> float | None:
        """None when Clef fails; the dispatcher then decides on load alone. repo, when known,
        joins the state as in the offline runs ({repo, issue}, modal/clef_difficulty.py)."""
        state = {"repo": repo, "issue": issue} if repo else {"issue": issue}
        body = {"model": self._model, "state": state, "questions": QUESTION}
        try:
            r = await self._http.post(self._url, json=body, timeout=self._timeout_s)
            r.raise_for_status()
            return float(r.json()["answers"]["difficulty"]["score"])
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as e:
            log.warning("difficulty prediction failed: %s", e)
            return None
