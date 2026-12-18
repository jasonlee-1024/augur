"""Session progress (Q2) from Clef, mid-session (docs/priority_management.md).

Same question and state as modal/clef_progress.py, the offline run that calibrated the
remaining-time estimate; keep the two in sync. The state there is built from saved
trajectories; here from the OpenAI chat messages of the session's next request, where an
assistant message carries its shell command in tool_calls[].function.arguments.command and
each tool (or user) message after it is that command's observation.
"""

from __future__ import annotations

import json
import logging

import httpx

from predictor.difficulty_predictor import _text, extract_issue

log = logging.getLogger(__name__)

STEP_LIMIT = 200
AGENT = ("An AI coding agent working alone in a shell on a checkout of `repo`, trying to "
         "resolve `issue`. It runs one shell command per step and ends the session by "
         f"submitting its patch. It is stopped after {STEP_LIMIT} commands.")
EARLIER_CMD_CHARS = 200
RECENT_STEPS = 8
RECENT_NOTE_CHARS = 600
RECENT_CMD_CHARS = 1500
RECENT_OUT_HEAD, RECENT_OUT_TAIL = 800, 700
EARLIER_BUDGET_CHARS = 30_000

QUESTION = {
    "progress": {
        "type": "score",
        "instructions": "How much of the work needed to resolve `issue` has the agent "
                        "completed?",
        "criteria": [
            ("About 25%, e.g., the agent is still exploring the repository or reproducing "
             "the problem."),
            "About 50%, e.g., the agent has found the cause and is starting to write a fix.",
            "About 75%, e.g., the agent has written a fix and is testing it.",
            "About 100%, e.g., the fix is tested and only submitting remains.",
        ],
    },
}


def _clip(s: str, n: int) -> str:
    s = s or ""
    return s if len(s) <= n else s[:n] + f" ...[{len(s) - n} chars cut]"


def _head_tail(s: str, head: int, tail: int) -> str:
    s = s or ""
    if len(s) <= head + tail:
        return s
    return s[:head] + f"\n...[{len(s) - head - tail} chars cut]...\n" + s[-tail:]


def _commands(message: dict) -> list[str]:
    cmds = []
    for call in message.get("tool_calls") or []:
        args = (call.get("function") or {}).get("arguments") or ""
        try:
            parsed = json.loads(args) if isinstance(args, str) else args
            cmds.append(str(parsed.get("command", "")))
        except (ValueError, AttributeError):
            cmds.append(str(args))
    return cmds


def parse_steps(messages: list[dict]) -> list[dict]:
    """-> one dict per agent step: note (assistant text), commands, observation."""
    steps = []
    for m in messages:
        if m.get("role") == "assistant":
            steps.append({"note": _text(m.get("content")), "commands": _commands(m), "obs": []})
        elif m.get("role") in ("tool", "user") and steps:
            steps[-1]["obs"].append(_text(m.get("content")))
    return steps


def _exit_code(obs: str) -> str:
    if "<returncode>" in obs:
        return obs.split("<returncode>", 1)[1].split("</returncode>", 1)[0].strip()
    return "?"


def _output(obs: str) -> str:
    if "<output>" in obs:
        return obs.split("<output>", 1)[1].rsplit("</output>", 1)[0]
    return obs


def build_state(repo: str, issue: str, steps: list[dict], k: int) -> dict:
    """State after step k (its output seen), before step k+1."""
    earlier, recent = steps[:max(0, k - RECENT_STEPS)], steps[max(0, k - RECENT_STEPS):k]
    lines = []
    for i, s in enumerate(earlier, 1):
        codes = ",".join(_exit_code(o) for o in s["obs"]) or "?"
        lines.append(f"{i}: {_clip(' && '.join(s['commands']), EARLIER_CMD_CHARS)} "
                     f"-> exit {codes}")
    if sum(len(l) for l in lines) > EARLIER_BUDGET_CHARS:
        head, tail, size = [], [], 0
        for l in lines[:20]:
            head.append(l)
            size += len(l)
        for l in reversed(lines[20:]):
            if size + len(l) > EARLIER_BUDGET_CHARS:
                break
            tail.insert(0, l)
            size += len(l)
        lines = head + [f"...[{len(lines) - len(head) - len(tail)} steps omitted]..."] + tail
    first = k - len(recent) + 1
    return {
        "repo": repo,
        "issue": issue,
        "agent": AGENT,
        "commands_run": k,
        "earlier_steps": lines,
        "recent_steps": [{
            "step": first + j,
            "agent_note": _clip(s["note"].strip(), RECENT_NOTE_CHARS),
            "command": _clip(" && ".join(s["commands"]), RECENT_CMD_CHARS),
            "exit_code": ",".join(_exit_code(o) for o in s["obs"]) or "?",
            "output": _head_tail("\n".join(_output(o) for o in s["obs"]),
                                 RECENT_OUT_HEAD, RECENT_OUT_TAIL),
        } for j, s in enumerate(recent)],
    }


def state_from_messages(repo: str, messages: list[dict]) -> tuple[dict, int]:
    """-> (state, k): every step in `messages` counts as done."""
    steps = parse_steps(messages)
    return build_state(repo, extract_issue(messages), steps, len(steps)), len(steps)


class ClefProgress:
    def __init__(self, url: str, model: str, timeout_s: float, http: httpx.AsyncClient):
        self._url = f"{url.rstrip('/')}/v1/systemone"
        self._model = model
        self._timeout_s = timeout_s
        self._http = http

    async def progress(self, state: dict) -> float | None:
        """Raw progress score (expected level 0-3); None when Clef fails."""
        body = {"model": self._model, "state": state, "questions": QUESTION}
        try:
            r = await self._http.post(self._url, json=body, timeout=self._timeout_s)
            r.raise_for_status()
            return float(r.json()["answers"]["progress"]["score"])
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as e:
            log.warning("progress prediction failed: %s", e)
            return None
