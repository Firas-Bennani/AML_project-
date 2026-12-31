"""The investigation, as a LangGraph graph.

    open_case -> think <-> act            the model picks its tools
                  act  -> check           code: ids, numbers, dates, accounts
                          check -> verify a second model reads claim + evidence
                          verify -> think one chance to correct what was refused (reopen)
                          verify -> end
"""
from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from operator import add
from typing import Annotated, TypedDict

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from opentelemetry import trace
from pydantic import BaseModel, Field, ValidationError

from investigator import telemetry, tools
from investigator.case import Case
from investigator.checks import NEXT_STEPS, Report, check, conclude
from investigator.llm import ChatModel, LLMError, Reply, Settings, arguments, json_in
from investigator.prompts import INVESTIGATOR, VERIFIER, VERSION

MAX_TURNS = 8           # calls to the investigator, corrections included
MAX_EVIDENCE = 14       # tool results per investigation
MAX_CORRECTIONS = 1


class Verdict(BaseModel):
    claim: str = Field(description="Claim id, e.g. C1")
    supported: bool
    reason: str = Field("", max_length=600, description="One short sentence")


class Verdicts(BaseModel):
    verdicts: list[Verdict]


SUBMIT = tools.spec("submit_report", "Ends the investigation with your claims and recommendation.", Report)
JUDGE = tools.spec("submit_verdicts", "Gives one verdict per claim.", Verdicts)


@dataclass
class Context:
    case: Case
    investigator: ChatModel
    verifier: ChatModel
    trace: object = None        # parent of every span of this investigation


class State(TypedDict):
    messages: Annotated[list[dict], add]
    evidence: Annotated[dict[str, dict], lambda a, b: a | b]
    calls: list[tuple[str, str, str]]       # tool calls waiting to be run
    turns: Annotated[int, add]
    corrections: Annotated[int, add]
    refused: Annotated[list[dict], add]     # every claim refused at least once
    report: Report | None
    report_call: str
    claims: list[dict]
    retry: bool
    previous: tuple[Report, list[dict]] | None      # first report, kept in case the correction never comes
    usage: Annotated[list[dict], add]


def _say(kind: str, **data) -> None:
    get_stream_writer()({"event": "step", "kind": kind, **data})


def _ask(ctx: Context, role: str, messages: list[dict], specs: list[dict]) -> tuple[Reply, dict]:
    model = ctx.verifier if role == "verifier" else ctx.investigator
    with telemetry.tracer.start_as_current_span(f"chat {model.name}", context=ctx.trace) as span:
        span.set_attributes({"gen_ai.operation.name": "chat", "gen_ai.request.model": model.name,
                             "gen_ai.provider.name": "openai-compatible", "gen_ai.agent.name": role})
        telemetry.content(span, "gen_ai.input.messages", telemetry.chat_messages(messages))
        r = model.chat(messages, specs)
        span.set_attributes({"gen_ai.usage.input_tokens": r.tokens_in, "gen_ai.usage.output_tokens": r.tokens_out})
        telemetry.content(span, "gen_ai.output.messages", telemetry.chat_messages([r.message]))
    return r, {"role": role, "tokens_in": r.tokens_in, "tokens_out": r.tokens_out, "seconds": round(r.seconds, 2)}


def _dump(data) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def open_case(state: State, runtime: Runtime[Context]) -> dict:
    card = {"id": "E1", "tool": "alert", "args": {}, "data": runtime.context.case.card()}
    _say("evidence", **card)
    return {"evidence": {"E1": card}, "messages": [
        {"role": "system", "content": INVESTIGATOR},
        {"role": "user", "content": f"Investigate this alert.\n{_dump({k: card[k] for k in ('id', 'data')})}"}]}


def think(state: State, runtime: Runtime[Context]) -> dict:
    last = state["turns"] >= MAX_TURNS - 1 or len(state["evidence"]) > MAX_EVIDENCE
    nudge = [{"role": "user", "content": "Stop investigating now and call submit_report with what you have."}] if last else []
    r, usage = _ask(runtime.context, "investigator", state["messages"] + nudge,
                    [SUBMIT] if last else [*tools.SPECS, SUBMIT])
    calls, new = r.calls, [*nudge, r.message]
    if not calls:
        written = json_in(r.message["content"])
        if written and "claims" in written:
            calls = [("", "submit_report", _dump(written))]
        else:
            new.append({"role": "user", "content": "Call a tool, or call submit_report to finish."})
    _say("turn", number=state["turns"] + 1, tools=[c[1] for c in calls], **{k: usage[k] for k in ("tokens_in", "tokens_out", "seconds")})
    return {"messages": new, "calls": calls, "turns": 1, "usage": [usage]}


def act(state: State, runtime: Runtime[Context]) -> dict:
    new, evidence, report, report_call = [], {}, None, ""

    def answer(call_id: str, content: str) -> None:
        # No id: the model wrote its call as text, so it is answered as text.
        new.append({"role": "tool", "tool_call_id": call_id, "content": content} if call_id
                   else {"role": "user", "content": content})

    for call_id, name, raw in state["calls"]:
        try:
            args = arguments(raw)
            if name == "submit_report":
                report, report_call = Report.model_validate(args), call_id
                continue        # answered once the claims have been checked
            same = next((e for e in [*state["evidence"].values(), *evidence.values()]
                         if e["tool"] == name and e["asked"] == args), None) if name in tools.TOOLS else None
            if same:
                answer(call_id, f"Already answered: see {same['id']}.")
                continue
            if len(state["evidence"]) + len(evidence) > MAX_EVIDENCE:
                answer(call_id, "Error: no tool call left. Call submit_report.")
                continue
            with telemetry.tracer.start_as_current_span(f"execute_tool {name}", context=runtime.context.trace) as span:
                span.set_attributes({"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": name})
                data = tools.run(runtime.context.case, name, args)
            e = {"id": f"E{len(state['evidence']) + len(evidence) + 1}", "tool": name, "args": args, "data": data}
            evidence[e["id"]] = e | {"asked": args}
            answer(call_id, _dump(e))
            _say("evidence", **e)
        except ValidationError as exc:
            first = exc.errors()[0]
            answer(call_id, f"Error: the report is not valid. {'.'.join(map(str, first['loc']))}: {first['msg']}")
        except ValueError as exc:
            answer(call_id, f"Error: {exc}")
            _say("tool_error", tool=name, error=str(exc)[:300])
    out = {"messages": new, "evidence": evidence, "calls": []}
    return out | ({"report": report, "report_call": report_call} if report else {})


def check_claims(state: State) -> dict:
    claims = []
    for i, c in enumerate(state["report"].claims, 1):
        problem = check(c, state["evidence"])
        claims.append({"id": f"C{i}", **c.model_dump(), "status": "refused" if problem else "unverified",
                       "refused_by": "code" if problem else None, "reason": problem})
    _say("checked", claims=len(claims), refused=sum(c["status"] == "refused" for c in claims))
    return {"claims": claims}


def verify(state: State, runtime: Runtime[Context]) -> dict:
    claims = [dict(c) for c in state["claims"]]
    pending = [c for c in claims if c["status"] == "unverified"]
    usage = []
    if pending:
        verdicts, usage = _verdicts(runtime.context, pending, state["evidence"])
        for c in pending:
            v = verdicts.get(c["id"])
            if v and v.supported:
                c["status"] = "verified"
            else:       # no verdict means no proof: the claim is dropped
                c |= {"status": "refused", "refused_by": "verifier",
                      "reason": v.reason or "not supported by the evidence" if v else "the verifier gave no verdict"}
    refused = [c for c in claims if c["status"] == "refused"]
    _say("verified", verified=len(claims) - len(refused), refused=len(refused))
    retry = bool(refused) and state["corrections"] < MAX_CORRECTIONS and state["turns"] < MAX_TURNS
    text = ("Refused claims:\n" + "\n".join(f"- \"{c['text']}\": {c['reason']}" for c in refused)
            + "\nCall submit_report again with every claim you keep. Correct the refused ones or drop them.") if retry else "Received."
    call = state["report_call"]
    return {"claims": claims, "usage": usage, "refused": refused, "corrections": int(retry), "retry": retry, "calls": [],
            "messages": [{"role": "tool", "tool_call_id": call, "content": text} if call else {"role": "user", "content": text}]}


def _verdicts(ctx: Context, claims: list[dict], evidence: dict) -> tuple[dict[str, Verdict], list[dict]]:
    cited = sorted({e for c in claims for e in c["evidence"]}, key=lambda e: int(e[1:]))
    question = _dump({"claims": [{k: c[k] for k in ("id", "text", "evidence")} for c in claims],
                      "evidence": [{k: evidence[e][k] for k in ("id", "tool", "args", "data")} for e in cited]})
    messages, usage = [{"role": "system", "content": VERIFIER}, {"role": "user", "content": question}], []
    for _ in range(2):
        r, u = _ask(ctx, "verifier", messages, [JUDGE])
        usage.append(u)
        raw = next((raw for _, name, raw in r.calls if name == "submit_verdicts"), None)
        try:
            found = arguments(raw) if raw else json_in(r.message["content"])
            if found:
                return {v.claim.strip().upper(): v for v in Verdicts.model_validate(found).verdicts}, usage
        except ValueError:      # bad JSON or bad shape (pydantic errors are ValueErrors)
            pass
    return {}, usage


def _after_think(state: State) -> str:
    return "act" if state["calls"] else END if state["turns"] >= MAX_TURNS else "think"


def _after_act(state: State) -> str:
    if state["report"]:
        return "check"
    return END if state["turns"] >= MAX_TURNS else "think"


def _after_verify(state: State) -> str:
    return "reopen" if state["retry"] else END


def reopen(state: State) -> dict:
    """Sets the refused report aside so that the next one is checked from scratch."""
    return {"report": None, "claims": [], "previous": (state["report"], state["claims"])}


def build():
    g = StateGraph(State, context_schema=Context)
    for name, node in (("open_case", open_case), ("think", think), ("act", act), ("check", check_claims),
                       ("verify", verify), ("reopen", reopen)):
        g.add_node(name, node)
    g.add_edge(START, "open_case")
    g.add_edge("open_case", "think")
    g.add_conditional_edges("think", _after_think, ["act", "think", END])
    g.add_conditional_edges("act", _after_act, ["check", "think", END])
    g.add_edge("check", "verify")
    g.add_conditional_edges("verify", _after_verify, ["reopen", END])
    g.add_edge("reopen", "think")
    return g.compile()


GRAPH = build()


def investigate(case: Case, investigator: ChatModel, verifier: ChatModel, settings: Settings | None = None) -> Iterator[dict]:
    """Yields one {"event": "step"} per action, then {"event": "result"} or {"event": "error"}."""
    start = {"messages": [], "evidence": {}, "calls": [], "turns": 0, "corrections": 0, "refused": [],
             "report": None, "report_call": "", "claims": [], "retry": False, "previous": None, "usage": []}
    state = start
    # The span is not made current: a generator can be resumed from another thread.
    span = telemetry.tracer.start_span("invoke_agent aml-investigator", attributes={
        "gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "aml-investigator", "gen_ai.request.model": investigator.name})
    context = Context(case, investigator, verifier, trace.set_span_in_context(span))
    try:
        for mode, chunk in GRAPH.stream(start, context=context,
                                        stream_mode=["custom", "values"], config={"recursion_limit": 60}):
            if mode == "custom":
                yield chunk
            else:
                state = chunk
        result = _result(state, case, investigator, verifier, settings or Settings())
        span.set_attributes({"aml.recommendation": result["recommendation"], "aml.claims_refused": result["claims_refused"]})
        yield {"event": "result", **result}
    except LLMError as exc:
        span.record_exception(exc)
        yield {"event": "error", "error": str(exc)}
    finally:
        span.end()


def _result(state: State, case: Case, investigator: ChatModel, verifier: ChatModel, settings: Settings) -> dict:
    report, claims, usage = state["report"], state["claims"], state["usage"]
    if report is None and state["previous"]:
        report, claims = state["previous"]
    recommendation, changed = conclude(report, claims, state["evidence"], case.past_precision)
    tokens_in, tokens_out = (sum(u[k] for u in usage) for k in ("tokens_in", "tokens_out"))
    shown = [c for c in claims if c["status"] == "verified"]
    return {
        "recommendation": recommendation, "proposed": report.recommendation if report else None, "changed_because": changed,
        "claims": shown, "refused": state["refused"],
        "claims_refused": len(state["refused"]), "corrections": state["corrections"],
        "next_steps": [NEXT_STEPS[s] for s in dict.fromkeys(report.next_steps)] if report else [],
        "evidence": [{k: e[k] for k in ("id", "tool", "args", "data")} for e in state["evidence"].values()],
        "accounts": {alias: real for real, alias in case.accounts.items()}, "payments": case.payment_ids,
        "risk_score": case.score.risk_score, "model": investigator.name, "verifier_model": verifier.name,
        "prompt_version": VERSION, "turns": state["turns"], "tokens_in": tokens_in, "tokens_out": tokens_out,
        "cost_usd": settings.cost(tokens_in, tokens_out), "llm_seconds": round(sum(u["seconds"] for u in usage), 1),
    }
