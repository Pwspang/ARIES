"""Check a served Graphify endpoint the way a harness reaches it.

Usage: mcp-check-graphify.py URL [query]
Run with the repository mounted read-only at /app. Expects GRAPHIFY_TOOLS (or the
default graph tools) to be exactly what the server lists. Checks that:
- the listed tools are exactly the allowed ones, with no PR tools and no project_path;
- no MCP resources are advertised;
- graph_stats reports nodes;
- query_graph returns nodes whose src= paths exist under /app;
- a project_path argument is ignored (the answer still comes from the pinned graph);
- a PR tool call is refused.
"""
import asyncio
import os
import re
import sys

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

DEFAULT_TOOLS = {"query_graph", "get_node", "get_neighbors", "get_community",
                 "god_nodes", "graph_stats", "shortest_path"}


def text(result) -> str:
    return "\n".join(getattr(c, "text", "") for c in result.content)


async def check(url: str, query: str) -> list[str]:
    failures = []
    expected = set(os.environ.get("GRAPHIFY_TOOLS", "").split()) or DEFAULT_TOOLS
    async with streamable_http_client(url) as (read, write):
        async with ClientSession(read, write) as session:
            init = await session.initialize()
            tools = (await session.list_tools()).tools
            names = {t.name for t in tools}
            print("tools:", ", ".join(sorted(names)))
            if names != expected:
                failures.append(f"tools {sorted(names)} != expected {sorted(expected)}")
            leaked = [t.name for t in tools if "project_path" in (t.input_schema.get("properties") or {})]
            if leaked:
                failures.append(f"project_path still in schemas of {leaked}")
            if init.capabilities.resources is not None:
                failures.append("server advertises resources")

            async def call(name, args, show=900):
                result = await session.call_tool(name, args)
                print(f"{name} {args} isError={bool(result.is_error)}\n{text(result)[:show]}\n")
                return result

            if "graph_stats" in names:
                stats = await call("graph_stats", {})
                nodes = re.search(r"Nodes:\s*(\d+)", text(stats))
                if stats.is_error or not nodes or int(nodes.group(1)) == 0:
                    failures.append("graph_stats reports no nodes")
            if "query_graph" in names:
                query_result = await call("query_graph", {"question": query, "token_budget": 600})
                sources = sorted(set(re.findall(r"\bsrc=([^\s\]]+)", text(query_result))))
                missing = [s for s in sources if not os.path.exists(os.path.join("/app", s))]
                if query_result.is_error or not sources:
                    failures.append("query_graph returned no source nodes")
                elif missing:
                    failures.append(f"query_graph sources missing under /app: {missing[:5]}")
                if "graph.json" in text(query_result) and "graphify-out/graph.json" not in text(query_result):
                    failures.append("query header shows a graph path other than graphify-out/graph.json")
                pinned = await call("query_graph", {"question": query, "token_budget": 600,
                                                    "project_path": "/tmp"}, show=200)
                if pinned.is_error or text(pinned) != text(query_result):
                    failures.append("project_path changed the answer")
            refused = await call("list_prs", {}, show=200)
            if not refused.is_error:
                failures.append("list_prs was not refused")
    return failures


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    failures = asyncio.run(check(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "main entry point"))
    for failure in failures:
        print("FAIL:", failure, file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
