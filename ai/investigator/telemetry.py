"""Optional traces, in the OpenTelemetry format that Langfuse, Grafana and others read.

Off unless OTEL_EXPORTER_OTLP_ENDPOINT is set. Prompts and answers are only
included with AI_TRACE_CONTENT=true, because they contain case data.
"""
from __future__ import annotations

import json
import os

from opentelemetry import trace

tracer = trace.get_tracer("aml.investigator")
WITH_CONTENT = os.getenv("AI_TRACE_CONTENT", "false").lower() == "true"


def setup() -> bool:
    if not (os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT") or os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")):
        return False
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor
    provider = TracerProvider(resource=Resource.create({"service.name": os.getenv("OTEL_SERVICE_NAME", "aml-investigator")}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
    return True


def content(span, key: str, value) -> None:
    if WITH_CONTENT:
        span.set_attribute(key, value if isinstance(value, str) else json.dumps(value, ensure_ascii=False))


def chat_messages(messages: list[dict]) -> list[dict]:
    """Messages in the GenAI semantic convention shape."""
    out = []
    for m in messages:
        parts = [{"type": "text", "content": m["content"]}] if m.get("content") else []
        parts += [{"type": "tool_call", "id": c["id"], "name": c["function"]["name"], "arguments": c["function"]["arguments"]}
                  for c in m.get("tool_calls", [])]
        out.append({"role": m["role"], "parts": parts})
    return out
