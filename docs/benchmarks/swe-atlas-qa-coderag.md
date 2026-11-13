# SWE-Atlas QA with a CodeRAG tool

This experiment measures how much of an agent's [SWE-Atlas QA](swe-atlas-qa.md)
tool use is code retrieval when a code RAG is available. Three retrieval
backends are served: [claude-context](https://github.com/zilliztech/claude-context)
(`coderag`), the [SWE-QA-Agent baseline](#swe-qa-agent-baseline-sweqa)
(`sweqa`) over the same index, and the [Graphify code graph](#graphify-backend-graphify)
(`graphify`). ARIES code is unchanged. Each run's profile adds one backend as a
URL server under `harness.mcp_servers` (see [MCP configuration](../implementation/harnesses.md#model-context-protocol-mcp)).
The tooling is in [`scripts/sweatlas-coderag/`](../../scripts/sweatlas-coderag/).

Giving the agent a tool, and telling it to use the tool, changes the
experimental method, so record the CodeRAG runs as such. Run each repository's
baseline profile too, so the two can be compared.

Neither OpenClaw nor Hermes puts an MCP server's `instructions` into the prompt.
Both show the model only each tool's description; OpenClaw also caps each
description at 1,200 characters. In smoke runs with claude-context's default
description, agents never called the tool. So by default the `coderag`
profiles set [`benchmark.instruction_append`](swe-atlas-qa.md#harness-prompt-append)
to require the tool for locating code:

> A semantic code search tool, search_code from the coderag MCP server, indexes
> the repository at /app. You MUST use it (path "/app" plus a natural-language
> query) to locate code instead of grep, find or ls. Use shell commands only to
> read specific lines from files the tool returned, or to run code.

Set `CODERAG_INSTRUCTION_APPEND` to change this text, or to an empty value to
omit it. Baseline profiles never set it. The judge never sees the appended
text.

## SWE-QA-Agent baseline (`sweqa`)

The `sweqa` server is the code-retrieval baseline for comparisons. It gives the
agent the action space of SWE-QA-Agent, the agent of the SWE-QA benchmark for
repository-level code QA (Peng et al., [arXiv 2509.14635v1](https://arxiv.org/abs/2509.14635);
ACL 2026 Findings): three read-only retrieval tools and nothing else.

| Tool | Paper action | Behavior |
| --- | --- | --- |
| `get_repo_structure(path?, max_depth?)` | GetRepoStructure (`tree`) | Directory tree of `/app`, 3 levels by default; deeper directories show an entry count. Hides dot-entries like `tree`, and skips `node_modules`, `__pycache__`, `site-packages` and `bower_components`. At most 1,500 entries. |
| `search_content(query, limit?)` | SearchContent (RAG) | Hybrid dense + BM25 search over the same offline collection as `search_code`; 10 snippets by default, at most 30, each with its file path and line range. |
| `read_file(path, start_line?, end_line?)` | ReadFile | File contents with line numbers; at most 2,000 lines or 200,000 characters per call. Refuses paths outside `/app`, including through symlinks. |

The authors did not release SWE-QA-Agent, so the tools follow the paper's
descriptions. Report these deviations with results:

- SearchContent in the paper uses voyage-code-3. Here it uses the existing
  index: Qwen3-Embedding-4B, claude-context's AST chunks and hybrid BM25.
  Qwen3-Embedding-4B has the best MRR on Agent Retrieval Bench
  ([arXiv 2607.24882](https://arxiv.org/abs/2607.24882)).
- The structure listing is depth-limited so that large repositories fit in the
  context.
- claude-context's AST chunks can report a start line a few lines late. The
  server re-anchors each hit on the file, so line ranges from `search_content`
  can be passed to `read_file` directly. `search_code` returns the unadjusted
  numbers.

The server is [`image/serve-sweqa.mjs`](../../scripts/sweatlas-coderag/image/serve-sweqa.mjs).
It runs from the same image, connects to Milvus as the read-only
`coderag_serve` user, and binds `0.0.0.0:8221-8231`. `coderag.sh serve-sweqa`
starts it for every repository, and `coderag.sh check-sweqa` checks all three
tools and the path guard. The `sweqa` profiles append this instruction by
default; set `SWEQA_INSTRUCTION_APPEND` to change it or to an empty value to
omit it:

> Three code-retrieval tools from the sweqa MCP server cover the repository at
> /app: get_repo_structure (directory tree), search_content (semantic code
> search returning snippets with file paths and line ranges) and read_file
> (file contents with line numbers, optionally a line range). You MUST use
> these tools for all code retrieval (exploring the layout, locating code and
> reading files) instead of shell commands such as ls, find, grep, rg, cat,
> sed or head. Use the shell only to run or build code.

Unlike the `coderag` instruction, this one also moves file reads into the
tools, so the share of calls through the backend can be compared with the
retrieval share of a run without tools.

## Graphify backend (`graphify`)

The `graphify` server exposes a code graph built by
[Graphify](https://github.com/Graphify-Labs/graphify) (PyPI `graphifyy`
0.9.108, Apache-2.0) instead of a vector index. `graphify extract --code-only`
parses each repository with tree-sitter into a graph whose nodes are files,
classes, functions and methods (with their file and line) and whose edges are
`calls`, `imports_from`, `references`, `contains`, `method`, `inherits` and
similar. Each edge is tagged `EXTRACTED` (read from the source) or `INFERRED`
(resolved across files). The build uses no LLM and no embeddings, so serving
needs no embedding endpoint.

| Tool | Behavior |
| --- | --- |
| `query_graph(question, mode?, depth?, token_budget?, context_filter?, demote_docs?)` | Picks start nodes whose names match words of the question (IDF and trigram scoring, not semantic), then walks the graph (BFS by default, depth 3) and lists the nodes and edges it reaches, cut to `token_budget` (2,000 by default). |
| `get_node(label)` | One node's details. An ambiguous name returns the candidates with a `path::symbol` retry hint. |
| `get_neighbors(label, relation_filter?, token_budget?)` | A node's edges, each with its relation, confidence and call-site location. |
| `shortest_path(source, target, max_hops?, undirected?)` | How two symbols connect, ending with the weakest hop's confidence. |
| `get_community(community_id)`, `god_nodes(top_n?)`, `graph_stats()` | Architecture overview: one detected cluster, the most-connected nodes, and graph counts. |

Results name files relative to `/app`, with line numbers, but contain no code,
so the agent reads `/app/<file>` itself. The server is
[`graphify-image/serve-graphify.py`](../../scripts/sweatlas-coderag/graphify-image/serve-graphify.py),
a wrapper around Graphify's own Streamable HTTP server. Report these
deviations from stock Graphify with results:

- Graphify's GitHub PR tools (`list_prs`, `get_pr_impact`, `triage_prs`) are
  never exposed, and no MCP resources are advertised.
- The optional `project_path` argument that stock Graphify adds to every tool
  is removed, so every call answers from the repository's own graph.
- Each tool description starts with a sentence saying that result paths are
  relative to `/app`.
- `GRAPHIFY_TOOLS` can narrow the seven tools further; that changes what the
  agent sees.
- The graph is code-only (`--code-only`): no semantic pass over docs. The image
  adds the `sql` and `terraform` extras so `.sql` and `.hcl` files are parsed.
  Graphify skips files that look like secrets (`.env`, `*.pem`), and honors
  `.gitignore`, so `node_modules` is not in the graph.

The `graphify` profiles append this instruction by default; set
`GRAPHIFY_INSTRUCTION_APPEND` to change it or to an empty value to omit it:

> Code-graph tools from the graphify MCP server index the repository at /app:
> query_graph (code related to a question, with its call/import/reference
> neighbourhood), get_node and get_neighbors (one symbol and its edges),
> shortest_path (how two symbols connect), and get_community, god_nodes and
> graph_stats (architecture overview). Results give file paths relative to
> /app with line numbers. You MUST use these tools to locate code instead of
> grep, find or ls. Use shell commands only to read specific lines of files the
> tools returned, or to run code.

Like the `coderag` instruction, it leaves file reads to the shell.

**Cost.** Measured on 2026-11-13 on a 32-core host:

| Repository | Nodes | Edges | Build |
| --- | ---: | ---: | ---: |
| grafana_grafana | 88,814 | 401,434 | 437 s |
| automattic_wp_calypso | 72,505 | 264,479 | 432 s |
| grafana_k6 | 65,294 | 171,110 | 152 s |
| trufflesecurity_trufflehog | 17,993 | 114,947 | 42 s |
| secdev_scapy | 15,049 | 45,076 | 24 s |
| minio_minio | 14,374 | 55,088 | 25 s |
| kovidgoyal_kitty | 13,330 | 43,544 | 32 s |
| simple_login_app | 5,139 | 16,913 | 17 s |
| paperless_ngx_paperless_ngx | 3,484 | 7,176 | 9 s |
| drakkan_sftpgo | 1,479 | 5,145 | 6 s |
| foxcpp_maddy | 1,450 | 5,801 | 4 s |

Code checked into the repository is in the graph, including k6's `vendor/`
tree. The largest servers load in under 30 s and use about 0.5 GB. Each server
answers one call at a time: `query_graph` takes up to about 5 s on grafana when
alone, and with 4 concurrent sessions a call waited up to 18.6 s (wp-calypso:
7.9 s), with identical answers and no errors. Calls queue roughly in
proportion to `execution.concurrency` per repository, so the profiles set
`timeout_seconds: 120`. Lookups (`get_node`, `get_neighbors`, `shortest_path`)
take well under a second.

## Design

```
offline   coderag.sh extract ─► .cache/coderag/repos/<slug>          (/app copied out of the pinned image)
          coderag.sh build   ─► Milvus  hybrid_code_chunks_swe_atlas_<slug>_<md5("/app")[:8]>
serve     coderag-serve-<slug>: supergateway (SSE) ─ claude-context-mcp (stdio), Milvus user coderag_serve (read-only)
          coderag-sweqa-<slug>: supergateway (SSE) ─ serve-sweqa.mjs (stdio), same collection and user
offline   coderag.sh graphify-build ─► .cache/coderag/graphify/<slug>/graphify-out/graph.json (AST only)
serve     graphify-serve-<slug>: serve-graphify.py (Streamable HTTP /mcp), graph mounted read-only
run       ARIES OpenClaw harness ─► http://<host>:82NN/sse ─► coderag__search_code or sweqa__{get_repo_structure,search_content,read_file}
                                 ─► http://<host>:824N/mcp ─► graphify__{query_graph,get_node,get_neighbors,shortest_path,…}
measure   retrieval_share.py runs/<run-id> …                        (harness telemetry, not bridge logs)
```

- **One server per repository, on the host.** The 124 QA tasks use 11
  repositories. Each task's repository sits at `/app` in its own image. A
  stdio MCP server would run in the harness container, which has no copy of
  `/app`. So each repository gets a server on the host instead. Each
  per-repository profile points at that repository's server.
- **The index is built offline.** `coderag.sh build` indexes a repository
  before any run, using claude-context's own construction code: the MCP
  server's config and embedding factory, plus the AST splitter that
  `index_codebase` uses by default. The build is accepted only if all three hold:
  - indexing reports `completed`;
  - Milvus holds exactly the reported number of chunks (the library drops
    failed non-embedding batches with only a log line, and this check catches
    that);
  - a sample search returns results.

  Each accepted build writes a manifest with the embedding model, the package
  versions, and the image digest. Agent time never includes indexing.
- **Serving is read-only.** Milvus runs with authorization enabled. The
  servers connect as `coderag_serve`, which may only list, load, query and
  search. claude-context always lists `index_codebase` and `clear_index`, and
  the agent can call them, but Milvus refuses the writes. Background sync and
  the trigger watcher are both turned off.
- **Paths match the sandbox.** The build and every server mount the
  repository read-only at `/app`. The collection name hashes that path, and
  `search_code` checks that the path exists on the server's filesystem. So the
  agent can pass the `/app` it sees, and result paths match the sandbox. Each
  repository gets its own collection through `CODE_CHUNKS_COLLECTION_NAME_OVERRIDE`.
- **Parallel runs are safe.** supergateway's SSE mode starts one
  claude-context process per MCP session, so `execution.concurrency` above 1
  is fine.

**Query instruction.** Instruction-tuned embedding models such as Qwen3-Embedding expect each
query in the form `Instruct: <task>\nQuery:<text>`. claude-context doesn't add this.
`CODERAG_QUERY_INSTRUCTION` in `embedding.env` sets the instruction, and
[`image/serve-mcp.mjs`](../../scripts/sweatlas-coderag/image/serve-mcp.mjs) prefixes it to the
search query only. Documents are indexed without it, so changing it needs only
`coderag.sh serve`, not a rebuild. BM25 still sees the raw query.

Build and serve must use the same embedding provider and model, because each
query is embedded when it is made. The servers are reached the same way as
[external SGLang](../configuration.md#external-sglang): the address must be
reachable from both the ARIES host and the harness containers.
`localhost` won't work. The claude-context servers bind `0.0.0.0:8201-8211`
(8101+ collided with a model endpoint on 8102), the `sweqa` servers
`0.0.0.0:8221-8231` and the `graphify` servers `0.0.0.0:8241-8251`, while
Milvus binds only to host loopback. All servers sit on the `coderag` Docker
network, not the default bridge: a container on the default bridge cannot
reach a port that another default-bridge container publishes on the host
address.

The Graphify graph is built the same way as the index: offline, from the
read-only `/app` copy, before any run. `coderag.sh graphify-build` accepts a
build only if `graph.json` has nodes and edges and every code node's file is
relative to `/app`, and writes `.cache/coderag/build/manifest-graphify-<slug>.json`
with the Graphify version, graph schema version, counts, build time, the
Graphify image ID and the task image digest. The server mounts the graph
read-only and runs from the graph's directory, so query output names
`graphify-out/graph.json`, not a host path.

## Steps

Run these from the repository root. State goes in `.cache/coderag`, which is
gitignored; set `CODERAG_STATE` to use a different directory. That state
includes the extracted repositories, the Milvus data, generated passwords,
manifests, and generated profiles.

1. Run `./bin/aries setup` on any SWE-Atlas QA profile so that
   `.cache/swe-atlas-qa` exists.
2. Run `scripts/sweatlas-coderag/coderag.sh repos`, then
   `scripts/sweatlas-coderag/coderag.sh extract`.
3. Copy `scripts/sweatlas-coderag/embedding.env.example` to
   `.cache/coderag/embedding.env` and point it at an OpenAI-compatible
   embedding endpoint.
4. Run `scripts/sweatlas-coderag/coderag.sh up`. This creates the Docker
   network `coderag`, starts Milvus `v2.6.4`, builds the
   `aries-coderag:0.1.15` image, and sets up the two Milvus users. The
   passwords go in `.cache/coderag/secrets.env` with mode 0600.
5. Run `scripts/sweatlas-coderag/coderag.sh build`. It writes
   `.cache/coderag/build/manifest-<slug>.json` for each accepted build.
6. Run `scripts/sweatlas-coderag/coderag.sh serve`, then
   `scripts/sweatlas-coderag/coderag.sh check`. For the baseline, also run
   `coderag.sh serve-sweqa` and `coderag.sh check-sweqa`. The check runs from a
   container on Docker's default bridge network, the same path a harness
   container takes. It lists the tools, runs `search_code` on `/app`, confirms
   that `clear_index` is refused, and confirms the row count did not change.
7. For the Graphify backend, run `coderag.sh graphify-image`,
   `coderag.sh graphify-build`, `coderag.sh serve-graphify` and
   `coderag.sh check-graphify`. It needs neither Milvus nor the embedding
   endpoint, only steps 1 and 2. The check runs from a container on the default
   bridge network with the repository at `/app`. It confirms that the tool list
   is exactly the allowed tools, with no PR tools, no `project_path` and no
   resources. It confirms that `graph_stats` reports nodes, that `query_graph`
   returns nodes whose files exist under `/app`, that a `project_path` argument
   does not change the answer, and that `list_prs` is refused. Set
   `GRAPHIFY_CHECK_QUERY` to change the question.
8. Run `scripts/sweatlas-coderag/coderag.sh profiles <base-profile>.json`. This
   writes a `coderag`, a `sweqa` and a `graphify` profile (each with its MCP
   server and appended instruction) and a `baseline` profile (none) for each
   repository into
   `.cache/coderag/profiles/`. Use your own SWE-Atlas QA profile as the base,
   with its model and judge. Then run `./bin/aries setup` and `./bin/aries` on
   each profile.
9. Run `python3 scripts/sweatlas-coderag/retrieval_share.py runs/<run-id> …`.

`coderag.sh ports` lists each repository's ports and URLs. `coderag.sh down`
stops the servers and Milvus and keeps the index and graphs. To expose only
`search_code`, set `CODERAG_TOOLS=search_code`; to narrow the Graphify tools,
set `GRAPHIFY_TOOLS` (for example `query_graph get_node get_neighbors`) for
both `serve-graphify` and `check-graphify`. Either changes what the agent sees,
so report it with the results.

## Metric

`retrieval_share.py` reads the OpenClaw and Hermes session exports under each
task's `harness/telemetry/`. Hermes reaches MCP tools through a `tool_call`
wrapper; the script counts the wrapped tool name (`mcp__sweqa__read_file`). The
`sweqa` and `graphify` tools count only with their server prefix, because
Hermes also has a built-in `read_file` and the Graphify names are generic. It also reads OpenClaw's older `harness-turn-NN/telemetry/`
layout. In OpenClaw's exports, every `toolCall` part carries the tool's name,
and OpenClaw names MCP tools `<server>__<tool>`. The script has to read the
harness telemetry because MCP calls never pass through the ToolBridge, so
`bridge/tool-calls.jsonl` never shows them.

The **retrieval share** is the number of retrieval-tool calls (`search_code`,
the three `sweqa` tools, or the seven `graphify` tools) divided by the number of
all tool calls. The per-tool breakdown (`--json`, `coderag_by_tool`) separates
Graphify's overview tools from its lookups. The script reports it per task, then per
repository and overall. Each aggregate gives a micro average
(Σ retrieval / Σ calls) and a macro average (the mean of the per-task shares),
next to the evaluation score. The script counts other claude-context calls
separately, and flags `index_codebase` and `clear_index` as attempts to change
the index. `--json` prints every row and aggregate.
