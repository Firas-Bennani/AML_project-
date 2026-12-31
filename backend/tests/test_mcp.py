"""A real MCP client against the real server, on top of the running API."""
import asyncio
import json

import pytest

pytest.importorskip("mcp")
import mcp_server  # noqa: E402
from mcp import Client  # noqa: E402

from app.jobs.rescore_scheduler import run_once  # noqa: E402
from app.models.alert import Alert  # noqa: E402
from app.models.transaction import Transaction  # noqa: E402
from seed import INJECTION  # noqa: E402


@pytest.fixture()
def ask(client, monkeypatch):
    asyncio.run(run_once())
    verbs = []

    class Http:
        """TestClient behind the interface the server uses, noting every write."""
        headers = {}

        def post(self, path, **kw):
            verbs.append(("POST", path))
            return client.post(path, **kw)

        def get(self, path, **kw):
            verbs.append(("GET", path))
            return client.get(path, headers=self.headers, **kw)

    platform = mcp_server.Platform()
    platform.http = Http()
    monkeypatch.setattr(mcp_server, "platform", platform)

    def _ask(*calls):
        async def go():
            async with Client(mcp_server.mcp) as c:
                return [await c.call_tool(name, args) for name, args in calls]
        return asyncio.run(go())
    _ask.verbs = verbs
    return _ask


def test_every_tool_is_declared_read_only():
    async def go():
        async with Client(mcp_server.mcp) as c:
            return (await c.list_tools()).tools, (await c.list_prompts()).prompts, c.protocol_version
    tools, prompts, version = asyncio.run(go())
    assert version == "2026-07-28"
    assert len(tools) == 12 and all(t.annotations.read_only_hint and t.description for t in tools)
    listing = next(t for t in tools if t.name == "list_payments").input_schema
    assert set(listing["required"]) == {"alert_id", "account", "direction"} and listing["properties"]["direction"]["enum"] == ["sent", "received"]
    assert [p.name for p in prompts] == ["review_alert"]


def test_a_full_review_without_names_or_writes(ask, db):
    tx = db.query(Transaction).filter(Transaction.reference == INJECTION).one()
    alert = db.query(Alert).filter(Alert.transaction_id == tx.id).one().id
    r = ask(("list_alerts", {"limit": 50}), ("open_case", {"alert_id": alert}), ("account_summary", {"alert_id": alert, "account": "A1"}),
            ("trace_money", {"alert_id": alert, "account": "A1", "hours": 24}), ("read_references", {"alert_id": alert, "account": "A1"}),
            ("compare_with_population", {"alert_id": alert}), ("last_investigation", {"alert_id": alert}))
    assert not any(x.is_error for x in r), [x.content for x in r if x.is_error]
    data = [json.loads(x.content[0].text) for x in r]
    assert alert in [a["id"] for a in data[0]["alerts"]] and data[1]["sender"] == "A1"
    assert data[3]["max_delay_hours"] == 24 and data[4]["texts_that_try_to_instruct_an_ai"] == ["P0"]
    everything = json.dumps(data)
    for secret in (tx.sender_name, tx.receiver_name, tx.sender_account, tx.receiver_account):
        assert secret not in everything
    assert [v for v in ask.verbs if v[0] != "GET"] == [("POST", "/auth/login")]


def test_mistakes_are_explained(ask, db):
    alert = db.query(Alert).first().id
    r = ask(("open_case", {"alert_id": "nope"}), ("account_summary", {"alert_id": alert, "account": "A999"}),
            ("list_payments", {"alert_id": alert, "account": "A1", "direction": "sideways"}))
    assert all(x.is_error for x in r)
    assert "list_alerts" in r[0].content[0].text and "unknown account" in r[1].content[0].text
