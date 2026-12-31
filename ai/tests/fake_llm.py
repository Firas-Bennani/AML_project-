"""Models that misbehave on purpose, to test what the code around them guarantees."""
from __future__ import annotations

import json

from investigator.llm import Reply


def reply(*calls, text=""):
    done = [(f"c{i}", name, args if isinstance(args, str) else json.dumps(args)) for i, (name, args) in enumerate(calls)]
    message = {"role": "assistant", "content": text}
    if done:
        message["tool_calls"] = [{"id": i, "type": "function", "function": {"name": n, "arguments": a}} for i, n, a in done]
    return Reply(message, done, tokens_in=100, tokens_out=10, seconds=0.5)


def report(recommendation, *claims, steps=()):
    return ("submit_report", {"recommendation": recommendation, "next_steps": list(steps), "claims": [
        {"text": t, "evidence": e, "direction": d} for t, e, d in claims]})


class Fake:
    """Plays its replies in order, then repeats the last one. Keeps what it was sent."""

    def __init__(self, *replies, name="fake"):
        self.replies, self.name, self.seen = list(replies), name, []

    def chat(self, messages, tools):
        self.seen.append((json.loads(json.dumps(messages)), [t["function"]["name"] for t in tools]))
        r = self.replies[min(len(self.seen), len(self.replies)) - 1]
        return r(messages) if callable(r) else r


def judge(**verdicts):
    """A verifier that accepts everything except the claims named, e.g. judge(C2="wrong direction")."""
    def answer(messages):
        ids = [c["id"] for c in json.loads(messages[1]["content"])["claims"]]
        return reply(("submit_verdicts", {"verdicts": [
            {"claim": i, "supported": i not in verdicts, "reason": verdicts.get(i, "")} for i in ids]}))
    return Fake(answer, name="fake-verifier")
