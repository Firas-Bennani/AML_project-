"""Tries the MCP server the way an assistant does: starts it and talks to it over stdio.

    docker compose run --rm -T mcp python mcp_check.py
"""
import asyncio
import json
import os
import sys
from pathlib import Path

from mcp import Client
from mcp.client.stdio import StdioServerParameters


async def main() -> int:
    server = StdioServerParameters(command=sys.executable, args=[str(Path(__file__).with_name("mcp_server.py"))], env=dict(os.environ))
    async with Client(server) as c:
        names = [t.name for t in (await c.list_tools()).tools]
        print(f"Connected, protocol {c.protocol_version}, {len(names)} tools: {', '.join(names)}")

        async def ask(name, **args):
            r = await c.call_tool(name, args)
            if r.is_error:
                print("FAILED", name, r.content[0].text)
                raise SystemExit(1)
            return json.loads(r.content[0].text)

        alerts = await ask("list_alerts", status="ALL", limit=1)
        print(f"{alerts['total']} alerts. First one: {alerts['alerts'][0]}")
        case = await ask("open_case", alert_id=alerts["alerts"][0]["id"])
        print("Case:", case["alert_payment"])
        print("Usual behaviour:", await ask("usual_behaviour", alert_id=alerts["alerts"][0]["id"], account="A1"))
    print("ok: the MCP server works")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
