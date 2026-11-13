"""Serve one Graphify code graph read-only over Streamable HTTP for SWE-Atlas QA.

Wraps upstream `graphify.serve` (graphifyy 0.9.108, mcp 2.3) and narrows what the
agent sees:
- only the allowed graph tools are listed and callable (GRAPHIFY_TOOLS, default
  every graph tool); the GitHub PR tools are never exposed;
- the optional `project_path` argument is removed from every schema and dropped
  from calls, so every call answers from the one pinned graph;
- no MCP resources are advertised, so the action space is the tool list alone;
- each description says result paths are relative to /app.

Run from the graph's parent directory so the query header shows
`graphify-out/graph.json` instead of a host path.
Usage: serve-graphify.py --graph graphify-out/graph.json [--port 8000]
"""
import argparse
import os
from importlib.metadata import version

import graphify.serve as upstream
import uvicorn
from mcp import types
from mcp.server import Server
from starlette.responses import PlainTextResponse
from starlette.routing import Route

GRAPH_TOOLS = ("query_graph", "get_node", "get_neighbors", "get_community",
               "god_nodes", "graph_stats", "shortest_path")
UPSTREAM_BUILD_SERVER = upstream._build_server
NOTE = "Repository: /app; file paths in results are relative to /app. "


def allowed_tools() -> set[str]:
    names = os.environ.get("GRAPHIFY_TOOLS", "").split() or list(GRAPH_TOOLS)
    unknown = set(names) - set(GRAPH_TOOLS)
    if unknown:
        raise SystemExit(f"GRAPHIFY_TOOLS names unknown or unservable tools: {sorted(unknown)}")
    return set(names)


def build_server(graph_path: str, allowed: set[str]) -> Server:
    inner = UPSTREAM_BUILD_SERVER(graph_path)
    list_entry = inner.get_request_handler("tools/list")
    call_entry = inner.get_request_handler("tools/call")
    if list_entry is None or call_entry is None:
        raise SystemExit("upstream server has no tools/list or tools/call handler: mcp version mismatch")

    async def list_tools(ctx, params) -> types.ListToolsResult:
        result = await list_entry.handler(ctx, params)
        tools = []
        for tool in result.tools:
            if tool.name not in allowed:
                continue
            schema = dict(tool.input_schema)
            schema["properties"] = {k: v for k, v in (schema.get("properties") or {}).items() if k != "project_path"}
            tools.append(tool.model_copy(update={"input_schema": schema,
                                                 "description": NOTE + (tool.description or "")}))
        missing = allowed - {t.name for t in tools}
        if missing:
            raise RuntimeError(f"upstream no longer lists {sorted(missing)}")
        return types.ListToolsResult(tools=tools)

    async def call_tool(ctx, params: types.CallToolRequestParams):
        if params.name not in allowed:
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=f"Unknown tool: {params.name}")], isError=True)
        arguments = {k: v for k, v in (params.arguments or {}).items() if k != "project_path"}
        return await call_entry.handler(ctx, params.model_copy(update={"arguments": arguments}))

    return Server("graphify", version=version("graphifyy"), on_list_tools=list_tools, on_call_tool=call_tool)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--graph", default="graphify-out/graph.json")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    allowed = allowed_tools()
    if not os.path.isfile(args.graph):
        # Upstream would start as a graph-less multi-project server; with project_path removed
        # every call would fail, so refuse to start instead.
        raise SystemExit(f"graph not found: {args.graph}")
    # _build_http_app builds its server through the module-level _build_server.
    upstream._build_server = lambda graph_path: build_server(graph_path, allowed)
    app = upstream._build_http_app(args.graph, host=args.host, port=args.port, path="/mcp")
    # The graph loads while the app is built, so the server answers only once it is ready.
    app.router.routes.append(Route("/healthz", lambda _request: PlainTextResponse("ok")))
    print(f"graphify graph {args.graph} tools {sorted(allowed)} on http://{args.host}:{args.port}/mcp", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
