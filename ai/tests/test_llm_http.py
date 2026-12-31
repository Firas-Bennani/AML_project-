"""The real client against a local server that speaks the OpenAI protocol, quirks included."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from fastapi.testclient import TestClient

from investigator.llm import LLMError, OpenAICompatible, Settings, json_in

CLAIM = {"text": "A1 is the sender of the alert and has a complete history.", "evidence": ["E2"], "direction": "risk"}


class Provider(BaseHTTPRequestHandler):
    seen, status, headers_out, fail_first = [], None, {}, 0

    def log_message(self, *_):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).seen.append((dict(self.headers), body))
        if self.fail_first:
            type(self).fail_first -= 1
            return self.send(429, {"error": {"message": "slow down"}})
        if self.status:
            return self.send(self.status, {"error": {"message": "no"}})
        if "temperature" in body:           # like some reasoning models
            return self.send(400, {"error": {"message": "Unsupported parameter: temperature"}})
        names = {t["function"]["name"] for t in body["tools"]}
        if "submit_verdicts" in names:
            args = ("submit_verdicts", {"verdicts": [{"claim": "C1", "supported": True, "reason": "stated"}]})
        elif body["messages"][-1]["role"] == "tool":
            args = ("submit_report", {"recommendation": "ESCALATE", "claims": [CLAIM], "next_steps": ["ASK_PURPOSE"]})
        else:
            args = ("account_summary", {"account": "A1"})
        self.send(200, {"id": "x", "object": "chat.completion", "created": 0, "model": body["model"], "choices": [{
            "index": 0, "finish_reason": "tool_calls", "message": {"role": "assistant", "content": None, "tool_calls": [{
                "id": "call_1", "type": "function", "function": {"name": args[0], "arguments": json.dumps(args[1])},
                "extra_content": {"google": {"thought_signature": "abc"}}}]}}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100}})

    def send(self, code, data):
        raw = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        for k, v in self.headers_out.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)


@pytest.fixture()
def provider(monkeypatch):
    Provider.seen, Provider.status, Provider.headers_out, Provider.fail_first = [], None, {}, 0
    server = HTTPServer(("127.0.0.1", 0), Provider)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    for k, v in {"LLM_BASE_URL": f"http://127.0.0.1:{server.server_port}/v1", "LLM_MODEL": "small", "LLM_VERIFIER_MODEL": "big",
                 "LLM_API_KEY": "secret-key", "LLM_PRICE_INPUT": "1", "LLM_PRICE_OUTPUT": "2"}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    yield Provider
    server.shutdown()


def body(demo):
    tx, history, _, _ = next(d for d in demo if d[2] != "normal")
    near = {tx.sender_account, tx.receiver_account}
    return {"transaction": tx.model_dump(mode="json"), "full_history": list(near),
            "payments": [h.model_dump(mode="json") for h in history if {h.sender_account, h.receiver_account} & near]}


def test_whole_investigation_over_http(provider, demo):
    from service import app
    with TestClient(app) as c:
        assert c.get("/agent").json() | {"prompt_version": 0} == {"llm": True, "model": "small", "verifier_model": "big", "prompt_version": 0}
        events = [json.loads(line) for line in c.post("/investigate", json=body(demo)).text.splitlines()]
    result = events[-1]
    assert result["event"] == "result", result
    assert result["recommendation"] == "ESCALATE" and result["model"] == "small" and result["verifier_model"] == "big"
    assert (result["tokens_in"], result["tokens_out"], result["cost_usd"]) == (3000, 300, 0.0036)
    calls = [b for _, b in provider.seen if "temperature" not in b]
    assert [b["model"] for b in calls] == ["small", "small", "big"]
    assert calls[1]["messages"][2]["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == "abc"
    assert {k.lower(): v for k, v in provider.seen[0][0].items()}["authorization"] == "Bearer secret-key"
    assert "secret-key" not in json.dumps(events) + repr(Settings.from_env())


@pytest.mark.parametrize("status,hint", [(401, "LLM_API_KEY"), (404, "LLM_MODEL")])
def test_provider_errors_say_what_to_fix(provider, status, hint):
    provider.status = status
    with pytest.raises(LLMError, match=hint):
        OpenAICompatible("small", Settings.from_env()).chat([{"role": "user", "content": "x"}], [])


def ask():
    tool = {"type": "function", "function": {"name": "submit_verdicts", "parameters": {"type": "object"}}}
    return OpenAICompatible("small", Settings.from_env()).chat([{"role": "user", "content": "x"}], [tool])


def test_a_burst_limit_is_waited_out_but_not_a_daily_quota(provider, monkeypatch):
    waits = []
    monkeypatch.setattr("investigator.llm.time.sleep", waits.append)
    provider.fail_first, provider.headers_out = 2, {"retry-after": "7"}
    assert ask().calls and waits == [7, 7]
    provider.status, provider.headers_out = 429, {"retry-after": "1800"}
    with pytest.raises(LLMError, match="in 30 minutes"):
        ask()
    assert waits == [7, 7]


def test_a_slow_model_is_not_asked_again(monkeypatch):
    import socket
    silent = socket.create_server(("127.0.0.1", 0))      # accepts, never answers
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    with pytest.raises(LLMError, match="LLM_TIMEOUT_SECONDS"):
        OpenAICompatible("m", Settings(base_url=f"http://127.0.0.1:{silent.getsockname()[1]}/v1", timeout=0.3)).chat(
            [{"role": "user", "content": "x"}], [])
    silent.settimeout(0)
    silent.accept()
    with pytest.raises(BlockingIOError):    # one connection only
        silent.accept()


def test_unreachable_server(monkeypatch):
    monkeypatch.setattr("investigator.llm.time.sleep", lambda s: None)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    with pytest.raises(LLMError, match="LLM_BASE_URL"):
        OpenAICompatible("m", Settings(model="m", base_url="http://127.0.0.1:9/v1")).chat([{"role": "user", "content": "x"}], [])


def test_json_written_as_text():
    assert json_in("<think>{no}</think> Sure: {\"claims\": [1]} done") == {"claims": [1]}
    assert json_in("nothing") is None and json_in("{broken") is None


def test_traces_are_nested_and_private(demo, detector, monkeypatch):
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from detector.schemas import CaseRequest
    from investigator import telemetry
    from investigator.case import Case
    from investigator.graph import investigate
    from investigator.scripted import ScriptedModel
    memory, traces = InMemorySpanExporter(), TracerProvider()
    traces.add_span_processor(SimpleSpanProcessor(memory))
    monkeypatch.setattr(telemetry, "tracer", traces.get_tracer("test"))

    def spans(with_content):
        memory.clear()
        monkeypatch.setattr(telemetry, "WITH_CONTENT", with_content)
        list(investigate(Case(CaseRequest(**body(demo)), detector), ScriptedModel(), ScriptedModel()))
        return memory.get_finished_spans()

    private = spans(False)
    root = next(s for s in private if s.name.startswith("invoke_agent"))
    children = [s for s in private if s is not root]
    assert len(children) > 8 and all(s.parent.span_id == root.context.span_id for s in children)
    assert {s.attributes["gen_ai.operation.name"] for s in children} == {"chat", "execute_tool"}
    assert not any("messages" in k for s in private for k in s.attributes)
    assert any("gen_ai.input.messages" in s.attributes for s in spans(True))
