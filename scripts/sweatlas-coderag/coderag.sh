#!/usr/bin/env bash
# CodeRAG (claude-context) for SWE-Atlas QA: offline index build + read-only MCP serving.
# Guide: docs/benchmarks/swe-atlas-qa-coderag.md
#
#   coderag.sh repos                  group QA tasks by image into $STATE/repos.json
#   coderag.sh extract [slug...]      copy /app out of each pinned image into $STATE/repos/<slug>
#   coderag.sh up                     network, Milvus (auth on), RBAC users, image
#   coderag.sh build [slug...]        offline index build; accepted builds write $STATE/build/manifest-<slug>.json
#   coderag.sh serve [slug...]        start read-only SSE MCP servers (one per repo)
#   coderag.sh check [slug...]        tools, search_code, clear_index refused, rows unchanged (from another network)
#   coderag.sh serve-sweqa [slug...]  start the SWE-QA-Agent baseline servers (get_repo_structure,
#                                     search_content, read_file) over the same index
#   coderag.sh check-sweqa [slug...]  all three tools answer and read_file refuses paths outside /app
#   coderag.sh graphify-image         build the Graphify image (code-graph backend)
#   coderag.sh graphify-build [slug...]  offline AST-only code graph per repo into $STATE/graphify/<slug>;
#                                     accepted builds write $STATE/build/manifest-graphify-<slug>.json
#   coderag.sh serve-graphify [slug...]  start read-only Streamable HTTP Graphify MCP servers (one per repo)
#   coderag.sh check-graphify [slug...]  tool list, graph_stats, query_graph paths exist under /app,
#                                     project_path ignored, PR tools refused (from another network)
#   coderag.sh profiles BASE.json     per-repo coderag, sweqa, graphify and baseline ARIES profiles into
#                                     $STATE/profiles (all but baseline also set benchmark.instruction_append)
#   coderag.sh ports                  slug -> host ports -> MCP URLs (coderag, sweqa, graphify)
#   coderag.sh down                   stop MCP servers and Milvus (index and graphs kept)
#
# Environment:
#   CODERAG_STATE          state directory (default: <repo>/.cache/coderag; gitignored)
#   CODERAG_DATASET        SWE-Atlas checkout (default: <repo>/.cache/swe-atlas-qa)
#   CODERAG_EMBEDDING_ENV  embedding endpoint env file shared by build and serve (default: $STATE/embedding.env)
#   CODERAG_HOST_ADDR      address harness containers use to reach the servers (default: first `hostname -I`)
#   CODERAG_TOOLS          space-separated tool allow-list for the served endpoint (default: all four tools)
#   CODERAG_INSTRUCTION_APPEND  benchmark.instruction_append for the coderag profiles
#                          (default: require the tool for retrieval; set empty to omit)
#   SWEQA_INSTRUCTION_APPEND    benchmark.instruction_append for the sweqa profiles
#                          (default: require the three tools for all retrieval; set empty to omit)
#   GRAPHIFY_TOOLS         space-separated Graphify tool allow-list (default: all seven graph tools)
#   GRAPHIFY_INSTRUCTION_APPEND benchmark.instruction_append for the graphify profiles
#                          (default: require the graph tools to locate code; set empty to omit)
#   GRAPHIFY_CHECK_QUERY   query_graph question used by check-graphify (default: main entry point)
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo_root="$(cd "$here/../.." && pwd)"
STATE="$(mkdir -p "${CODERAG_STATE:-$repo_root/.cache/coderag}" && cd "${CODERAG_STATE:-$repo_root/.cache/coderag}" && pwd)"
DATASET="${CODERAG_DATASET:-$repo_root/.cache/swe-atlas-qa}"
EMBED_ENV="${CODERAG_EMBEDDING_ENV:-$STATE/embedding.env}"
HOST_ADDR="${CODERAG_HOST_ADDR:-$(hostname -I | awk '{print $1}')}"
TOOLS="${CODERAG_TOOLS:-}"
DEFAULT_INSTRUCTION_APPEND='A semantic code search tool, search_code from the coderag MCP server, indexes the repository at /app. You MUST use it (path "/app" plus a natural-language query) to locate code instead of grep, find or ls. Use shell commands only to read specific lines from files the tool returned, or to run code.'
INSTRUCTION_APPEND="${CODERAG_INSTRUCTION_APPEND-$DEFAULT_INSTRUCTION_APPEND}"
DEFAULT_SWEQA_INSTRUCTION_APPEND='Three code-retrieval tools from the sweqa MCP server cover the repository at /app: get_repo_structure (directory tree), search_content (semantic code search returning snippets with file paths and line ranges) and read_file (file contents with line numbers, optionally a line range). You MUST use these tools for all code retrieval (exploring the layout, locating code and reading files) instead of shell commands such as ls, find, grep, rg, cat, sed or head. Use the shell only to run or build code.'
SWEQA_INSTRUCTION_APPEND="${SWEQA_INSTRUCTION_APPEND-$DEFAULT_SWEQA_INSTRUCTION_APPEND}"
DEFAULT_GRAPHIFY_INSTRUCTION_APPEND='Code-graph tools from the graphify MCP server index the repository at /app: query_graph (code related to a question, with its call/import/reference neighbourhood), get_node and get_neighbors (one symbol and its edges), shortest_path (how two symbols connect), and get_community, god_nodes and graph_stats (architecture overview). Results give file paths relative to /app with line numbers. You MUST use these tools to locate code instead of grep, find or ls. Use shell commands only to read specific lines of files the tools returned, or to run code.'
GRAPHIFY_INSTRUCTION_APPEND="${GRAPHIFY_INSTRUCTION_APPEND-$DEFAULT_GRAPHIFY_INSTRUCTION_APPEND}"
GRAPHIFY_TOOLS="${GRAPHIFY_TOOLS:-}"

IMAGE=aries-coderag:0.1.15
GRAPHIFY_IMAGE=aries-graphify:0.9.108
MILVUS_IMAGE=milvusdb/milvus:v2.6.4
NET=coderag
MILVUS=coderag-milvus
PORT_BASE=8201
SWEQA_PORT_BASE=8221
GRAPHIFY_PORT_BASE=8241

repos_json() {
  [ -f "$STATE/repos.json" ] || { echo "$STATE/repos.json missing: run coderag.sh repos" >&2; exit 1; }
  echo "$STATE/repos.json"
}
slugs_all() { python3 -I -c 'import json,sys; print("\n".join(json.load(open(sys.argv[1]))))' "$(repos_json)"; }
index_of() { slugs_all | grep -nx "$1" | cut -d: -f1; }
port_of() { echo $((PORT_BASE + $(index_of "$1") - 1)); }
sweqa_port_of() { echo $((SWEQA_PORT_BASE + $(index_of "$1") - 1)); }
graphify_port_of() { echo $((GRAPHIFY_PORT_BASE + $(index_of "$1") - 1)); }
pick() { if [ $# -eq 0 ]; then slugs_all; else printf '%s\n' "$@"; fi; }
image_of() { python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]]["image"])' "$(repos_json)" "$1"; }

secrets() {
  if [ ! -f "$STATE/secrets.env" ]; then
    (
      umask 077
      echo "MILVUS_ROOT_PASSWORD=$(openssl rand -hex 16)"
      echo "CODERAG_BUILD_PASSWORD=$(openssl rand -hex 16)"
      echo "CODERAG_SERVE_PASSWORD=$(openssl rand -hex 16)"
    ) > "$STATE/secrets.env"
    chmod 600 "$STATE/secrets.env"
  fi
  # shellcheck disable=SC1091
  set -a; . "$STATE/secrets.env"; set +a
}

need_embedding() {
  [ -f "$EMBED_ENV" ] || {
    echo "$EMBED_ENV missing: copy $here/embedding.env.example there and fill in your endpoint" >&2; exit 1; }
}

repos() {
  python3 -I - "$DATASET/data/qa" "$STATE/repos.json" <<'EOF'
import json, pathlib, re, sys, tomllib
root, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
groups = {}
for task in sorted(root.glob("task-*/task.toml")):
    image = tomllib.loads(task.read_text())["environment"]["docker_image"]
    groups.setdefault(image, []).append(task.parent.name)
if not groups:
    sys.exit(f"no QA tasks under {root}: run ./bin/aries setup on a SWE-Atlas QA profile first")
repos = {}
for image, tasks in groups.items():
    m = re.search(r"swe_atlas_QnA_(.+?)_(?:[0-9a-f]{32}_qna_)?1\.0\d?$", image)
    slug = re.sub(r"[^a-z0-9]+", "_", (m.group(1) if m else image).lower()).strip("_")
    repos[slug] = {"image": image, "tasks": tasks}
out.write_text(json.dumps(repos, indent=2) + "\n")
for slug, entry in repos.items():
    print(f"{slug:30} {len(entry['tasks']):3} {entry['image']}")
EOF
}

extract() {
  mkdir -p "$STATE/repos"
  for slug in $(pick "$@"); do
    dest="$STATE/repos/$slug"
    if [ -f "$dest.digest" ]; then echo "skip $slug (already extracted)"; continue; fi
    image="$(image_of "$slug")"
    echo "== $slug <- $image"
    docker image inspect "$image" >/dev/null 2>&1 || docker pull -q "$image"
    digest="$(docker image inspect --format '{{index .RepoDigests 0}}' "$image")"
    ctr="$(docker create "$image" true)"
    rm -rf "$dest.tmp" && mkdir -p "$dest.tmp"
    if ! docker cp "$ctr:/app/." "$dest.tmp/"; then docker rm -f "$ctr" >/dev/null; exit 1; fi
    docker rm -f "$ctr" >/dev/null
    rm -rf "$dest" && mv "$dest.tmp" "$dest"
    printf '%s\n' "$digest" > "$dest.digest"
    echo "   $(du -sh "$dest" | cut -f1)  $digest"
  done
}

milvus_up() {
  docker network inspect "$NET" >/dev/null 2>&1 || docker network create "$NET" >/dev/null
  if ! docker container inspect "$MILVUS" >/dev/null 2>&1; then
    mkdir -p "$STATE/milvus/data"
    docker run -d --name "$MILVUS" --network "$NET" --restart unless-stopped \
      --security-opt seccomp:unconfined \
      -e ETCD_USE_EMBED=true -e ETCD_DATA_DIR=/var/lib/milvus/etcd \
      -e ETCD_CONFIG_PATH=/milvus/configs/embedEtcd.yaml \
      -e COMMON_STORAGETYPE=local -e DEPLOY_MODE=STANDALONE \
      -v "$STATE/milvus/data:/var/lib/milvus" \
      -v "$here/milvus/embedEtcd.yaml:/milvus/configs/embedEtcd.yaml:ro" \
      -v "$here/milvus/user.yaml:/milvus/configs/user.yaml:ro" \
      -p 127.0.0.1:19530:19530 -p 127.0.0.1:9091:9091 \
      "$MILVUS_IMAGE" milvus run standalone >/dev/null
  fi
  docker start "$MILVUS" >/dev/null
  for _ in $(seq 1 90); do
    curl -fsS http://127.0.0.1:9091/healthz >/dev/null 2>&1 && { echo "milvus healthy"; return; }
    sleep 2
  done
  echo "milvus did not become healthy" >&2; docker logs --tail 50 "$MILVUS" >&2; exit 1
}

image() { docker build -q -t "$IMAGE" "$here/image" >/dev/null && echo "built $IMAGE"; }

rbac() {
  docker run --rm --network "$NET" -e MILVUS_ADDRESS="$MILVUS:19530" \
    -e MILVUS_ROOT_PASSWORD -e CODERAG_BUILD_PASSWORD -e CODERAG_SERVE_PASSWORD \
    "$IMAGE" node setup-milvus.mjs
}

build() {
  need_embedding; mkdir -p "$STATE/build"
  for slug in $(pick "$@"); do
    [ -f "$STATE/repos/$slug.digest" ] || { echo "$slug not extracted (run coderag.sh extract $slug)" >&2; exit 1; }
    manifest="$STATE/build/manifest-$slug.json"; log="$STATE/build/build-$slug.log"
    rm -f "$manifest"
    echo "== build $slug"
    if ! docker run --rm --network "$NET" --env-file "$EMBED_ENV" \
      -e MILVUS_ADDRESS="$MILVUS:19530" -e MILVUS_TOKEN="coderag_build:$CODERAG_BUILD_PASSWORD" \
      -e CODE_CHUNKS_COLLECTION_NAME_OVERRIDE="swe_atlas_$slug" \
      -v "$STATE/repos/$slug:/app:ro" -v "$STATE/build:/out" \
      "$IMAGE" node build-index.mjs /app "/out/manifest-$slug.json.pending" > "$log" 2>&1; then
      rm -f "$manifest.pending"
      echo "   REJECTED: see $log" >&2; exit 1
    fi
    python3 -I - "$manifest.pending" "$manifest" "$STATE/repos/$slug.digest" <<'EOF'
import json, os, sys
pending, final, digest = sys.argv[1:]
m = json.load(open(pending))
m["image_digest"] = open(digest).read().strip()
json.dump(m, open(final, "w"), indent=2)
os.remove(pending)
print(f"   accepted ({m['indexed_files']} files, {m['total_chunks']} chunks)")
EOF
  done
}

serve() {
  need_embedding
  for slug in $(pick "$@"); do
    [ -f "$STATE/build/manifest-$slug.json" ] || { echo "no accepted build for $slug" >&2; exit 1; }
    port="$(port_of "$slug")"; name="coderag-serve-$slug"
    docker rm -f "$name" >/dev/null 2>&1 || true
    tool_args=(); for t in $TOOLS; do tool_args+=(--tools "$t"); done
    docker run -d --name "$name" --network "$NET" --restart unless-stopped --env-file "$EMBED_ENV" \
      -e MILVUS_ADDRESS="$MILVUS:19530" -e MILVUS_TOKEN="coderag_serve:$CODERAG_SERVE_PASSWORD" \
      -e CODE_CHUNKS_COLLECTION_NAME_OVERRIDE="swe_atlas_$slug" \
      -e CLAUDE_CONTEXT_BACKGROUND_SYNC=false -e CLAUDE_CONTEXT_TRIGGER_WATCHER=false \
      -v "$STATE/repos/$slug:/app:ro" -p "0.0.0.0:$port:8000" \
      "$IMAGE" supergateway --stdio "node /opt/coderag/serve-mcp.mjs" --port 8000 --healthEndpoint /healthz "${tool_args[@]}" >/dev/null
    echo "$slug -> http://$HOST_ADDR:$port/sse"
  done
}

# SWE-QA-Agent baseline (image/serve-sweqa.mjs): three read-only tools over the same
# collection, served with the read-only Milvus user.
serve_sweqa() {
  need_embedding
  for slug in $(pick "$@"); do
    [ -f "$STATE/build/manifest-$slug.json" ] || { echo "no accepted build for $slug" >&2; exit 1; }
    port="$(sweqa_port_of "$slug")"; name="coderag-sweqa-$slug"
    docker rm -f "$name" >/dev/null 2>&1 || true
    docker run -d --name "$name" --network "$NET" --restart unless-stopped --env-file "$EMBED_ENV" \
      -e MILVUS_ADDRESS="$MILVUS:19530" -e MILVUS_TOKEN="coderag_serve:$CODERAG_SERVE_PASSWORD" \
      -e CODE_CHUNKS_COLLECTION_NAME_OVERRIDE="swe_atlas_$slug" \
      -v "$STATE/repos/$slug:/app:ro" -p "0.0.0.0:$port:8000" \
      "$IMAGE" supergateway --stdio "node /opt/coderag/serve-sweqa.mjs" --port 8000 --healthEndpoint /healthz >/dev/null
    echo "$slug -> http://$HOST_ADDR:$port/sse"
  done
}

check_sweqa() {
  for slug in $(pick "$@"); do
    port="$(sweqa_port_of "$slug")"
    echo "== check-sweqa $slug via http://$HOST_ADDR:$port/sse"
    for _ in $(seq 1 30); do curl -fsS "http://$HOST_ADDR:$port/healthz" >/dev/null 2>&1 && break; sleep 1; done
    docker run --rm "$IMAGE" node mcp-check.mjs "http://$HOST_ADDR:$port/sse" "${CODERAG_CHECK_QUERY:-main entry point}" \
      || { echo "   FAILED" >&2; exit 1; }
    echo "   ok"
  done
}

rows() {  # slug -> current Milvus row count, queried as root
  docker run --rm --network "$NET" -e MILVUS_ADDRESS="$MILVUS:19530" -e TOKEN="root:$MILVUS_ROOT_PASSWORD" \
    -e COLLECTION="$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["collection"])' "$STATE/build/manifest-$1.json")" \
    "$IMAGE" node -e '
      const { MilvusClient } = require("@zilliz/milvus2-sdk-node");
      const c = new MilvusClient({ address: process.env.MILVUS_ADDRESS, token: process.env.TOKEN });
      c.query({ collection_name: process.env.COLLECTION, output_fields: ["count(*)"], consistency_level: "Strong" })
       .then(r => { console.log(r.data[0]["count(*)"]); process.exit(0); });'
}

check() {
  for slug in $(pick "$@"); do
    port="$(port_of "$slug")"
    before="$(rows "$slug")"
    echo "== check $slug (rows $before) via http://$HOST_ADDR:$port/sse"
    for _ in $(seq 1 30); do curl -fsS "http://$HOST_ADDR:$port/healthz" >/dev/null 2>&1 && break; sleep 1; done
    # Default bridge network, not $NET: the same path an ARIES harness container takes.
    docker run --rm "$IMAGE" node mcp-check.mjs "http://$HOST_ADDR:$port/sse" "${CODERAG_CHECK_QUERY:-main entry point}" --try-clear \
      || { echo "   FAILED" >&2; exit 1; }
    after="$(rows "$slug")"
    [ "$before" = "$after" ] || { echo "   rows changed $before -> $after" >&2; exit 1; }
    echo "   ok: rows unchanged ($after)"
  done
}

# Graphify backend (graphify-image/): an AST-only code graph per repository, built
# offline and served read-only. Needs no Milvus and no embedding endpoint.
graphify_image() {
  docker build -q -t "$GRAPHIFY_IMAGE" "$here/graphify-image" >/dev/null && echo "built $GRAPHIFY_IMAGE"
}

graphify_build() {
  mkdir -p "$STATE/build" "$STATE/graphify"
  image_id="$(docker image inspect --format '{{.Id}}' "$GRAPHIFY_IMAGE")" \
    || { echo "$GRAPHIFY_IMAGE missing: run coderag.sh graphify-image" >&2; exit 1; }
  for slug in $(pick "$@"); do
    [ -f "$STATE/repos/$slug.digest" ] || { echo "$slug not extracted (run coderag.sh extract $slug)" >&2; exit 1; }
    out="$STATE/graphify/$slug"; manifest="$STATE/build/manifest-graphify-$slug.json"
    log="$STATE/graphify/build-$slug.log"; name="graphify-build-$slug"
    rm -f "$manifest"; rm -rf "$out.tmp"; mkdir -p "$out.tmp"
    echo "== graphify-build $slug"
    start="$(date +%s)"
    # The repository is mounted read-only; graphify writes only under --out.
    if ! docker run --rm --name "$name" --user "$(id -u):$(id -g)" -e HOME=/tmp \
      -v "$STATE/repos/$slug:/app:ro" -v "$out.tmp:/out" \
      "$GRAPHIFY_IMAGE" graphify extract /app --code-only --out /out > "$log" 2>&1; then
      docker rm -f "$name" >/dev/null 2>&1 || true; rm -rf "$out.tmp"
      echo "   REJECTED: extract failed, see $log" >&2; exit 1
    fi
    seconds=$(( $(date +%s) - start ))
    if ! python3 -I - "$out.tmp/graphify-out/graph.json" "$manifest" "$STATE/repos/$slug.digest" \
      "$GRAPHIFY_IMAGE" "$image_id" "$seconds" <<'EOF'
import json, sys
graph_path, manifest, digest, image, image_id, seconds = sys.argv[1:]
g = json.load(open(graph_path))
nodes, edges = g.get("nodes") or [], g.get("links") or g.get("edges") or []
bad = [n.get("source_file") for n in nodes
       if (n.get("source_file") or "").startswith(("/", "..")) and n.get("file_type") == "code"]
if not nodes or not edges:
    sys.exit(f"   REJECTED: {len(nodes)} nodes, {len(edges)} edges")
if bad:
    sys.exit(f"   REJECTED: source_file not relative to /app: {bad[:3]}")
meta = g.get("graph") or {}
m = {"backend": "graphify", "graph_schema_version": meta.get("schema_version"),
     "graphify_version": meta.get("graphify_version"), "code_only": True,
     "nodes": len(nodes), "edges": len(edges), "built_at_commit": g.get("built_at_commit"),
     "graphify_image": image, "graphify_image_id": image_id,
     "image_digest": open(digest).read().strip(), "build_seconds": int(seconds)}
json.dump(m, open(manifest, "w"), indent=2)
print(f"   accepted ({m['nodes']} nodes, {m['edges']} edges, {m['build_seconds']} s)")
EOF
    then rm -rf "$out.tmp"; echo "   see $log" >&2; exit 1; fi
    rm -rf "$out" && mv "$out.tmp" "$out"
  done
}

serve_graphify() {
  # Not the default bridge: a client there (the check, or a harness container) cannot reach a
  # port published by another default-bridge container through the host address.
  docker network inspect "$NET" >/dev/null 2>&1 || docker network create "$NET" >/dev/null
  for slug in $(pick "$@"); do
    [ -f "$STATE/build/manifest-graphify-$slug.json" ] || { echo "no accepted graphify build for $slug" >&2; exit 1; }
    port="$(graphify_port_of "$slug")"; name="graphify-serve-$slug"
    docker rm -f "$name" >/dev/null 2>&1 || true
    # Working directory = the graph's parent, so query output names graphify-out/graph.json, not a host path.
    docker run -d --name "$name" --network "$NET" --restart unless-stopped -e GRAPHIFY_TOOLS="$GRAPHIFY_TOOLS" \
      -v "$STATE/graphify/$slug:/srv/graph:ro" -w /srv/graph -p "0.0.0.0:$port:8000" \
      "$GRAPHIFY_IMAGE" python /opt/graphify/serve-graphify.py --graph graphify-out/graph.json >/dev/null
    echo "$slug -> http://$HOST_ADDR:$port/mcp"
  done
}

check_graphify() {
  for slug in $(pick "$@"); do
    port="$(graphify_port_of "$slug")"
    echo "== check-graphify $slug via http://$HOST_ADDR:$port/mcp"
    # Large graphs (grafana, wp-calypso) take tens of seconds to load.
    for _ in $(seq 1 120); do curl -fsS "http://$HOST_ADDR:$port/healthz" >/dev/null 2>&1 && break; sleep 1; done
    # Default bridge network: the same path an ARIES harness container takes.
    docker run --rm -e GRAPHIFY_TOOLS="$GRAPHIFY_TOOLS" -v "$STATE/repos/$slug:/app:ro" "$GRAPHIFY_IMAGE" \
      python /opt/graphify/mcp-check-graphify.py "http://$HOST_ADDR:$port/mcp" "${GRAPHIFY_CHECK_QUERY:-main entry point}" \
      || { echo "   FAILED" >&2; exit 1; }
    echo "   ok"
  done
}

profiles() {
  base="${1:?usage: coderag.sh profiles BASE_PROFILE.json}"
  mkdir -p "$STATE/profiles"
  python3 -I - "$base" "$HOST_ADDR" "$PORT_BASE" "$(repos_json)" "$STATE/profiles" "$INSTRUCTION_APPEND" \
    "$SWEQA_PORT_BASE" "$SWEQA_INSTRUCTION_APPEND" "$GRAPHIFY_PORT_BASE" "$GRAPHIFY_INSTRUCTION_APPEND" <<'EOF'
import json, pathlib, sys
base_path, host, port_base = pathlib.Path(sys.argv[1]).resolve(), sys.argv[2], int(sys.argv[3])
repos = json.loads(pathlib.Path(sys.argv[4]).read_text())
out = pathlib.Path(sys.argv[5])
# variant -> (MCP server name, port base, instruction_append, URL path, transport, timeout);
# baseline has none. Graphify's query_graph takes seconds on the largest graphs, hence 120 s.
tools = {"coderag": ("coderag", port_base, sys.argv[6].strip(), "/sse", "sse", 60),
         "sweqa": ("sweqa", int(sys.argv[7]), sys.argv[8].strip(), "/sse", "sse", 60),
         "graphify": ("graphify", int(sys.argv[9]), sys.argv[10].strip(), "/mcp", "streamable-http", 120)}
base = json.loads(base_path.read_text())
for i, (slug, entry) in enumerate(repos.items()):
    for variant in ("coderag", "sweqa", "graphify", "baseline"):
        p = json.loads(json.dumps(base))
        p["name"] = f"{base['name']}-{variant}-{slug.replace('_', '-')}"
        # ARIES resolves these against the profile's directory; keep them pointing where the
        # base profile meant. output_dir and benchmark.root stay relative to the repo root.
        for key in ("versions_file", "overrides_file"):
            if p.get(key):
                p[key] = str((base_path.parent / p[key]).resolve())
        runtime_file = (p.get("runtime", {}).get("config") or {}).get("file")
        if runtime_file and not pathlib.Path(runtime_file).is_absolute():
            p["runtime"]["config"]["file"] = str((base_path.parent / runtime_file).resolve())
        p["benchmark"]["tasks"] = entry["tasks"]
        servers = [s for s in p["harness"].get("mcp_servers", []) if s.get("name") not in tools]
        p["benchmark"].pop("instruction_append", None)
        if variant in tools:
            server, base_port, instruction_append, url_path, transport, timeout = tools[variant]
            servers.append({"name": server, "url": f"http://{host}:{base_port + i}{url_path}",
                            "transport": transport, "timeout_seconds": timeout})
            if instruction_append:
                p["benchmark"]["instruction_append"] = instruction_append
        if servers:
            p["harness"]["mcp_servers"] = servers
        else:
            p["harness"].pop("mcp_servers", None)
        path = out / f"{p['name']}.json"
        path.write_text(json.dumps(p, indent=2) + "\n")
        print(path)
EOF
}

ports() {
  for slug in $(slugs_all); do
    echo "$slug coderag http://$HOST_ADDR:$(port_of "$slug")/sse sweqa http://$HOST_ADDR:$(sweqa_port_of "$slug")/sse" \
      "graphify http://$HOST_ADDR:$(graphify_port_of "$slug")/mcp"
  done
}

down() {
  for slug in $(slugs_all); do docker rm -f "coderag-serve-$slug" "coderag-sweqa-$slug" "graphify-serve-$slug" >/dev/null 2>&1 || true; done
  docker stop "$MILVUS" >/dev/null 2>&1 || true
}

cmd="${1:-}"; shift || true
case "$cmd" in
  repos) repos ;;
  extract) extract "$@" ;;
  up) secrets; milvus_up; image; rbac ;;
  build) secrets; build "$@" ;;
  serve) secrets; serve "$@" ;;
  check) secrets; check "$@" ;;
  serve-sweqa) secrets; serve_sweqa "$@" ;;
  check-sweqa) check_sweqa "$@" ;;
  graphify-image) graphify_image ;;
  graphify-build) graphify_build "$@" ;;
  serve-graphify) serve_graphify "$@" ;;
  check-graphify) check_graphify "$@" ;;
  profiles) profiles "$@" ;;
  ports) ports ;;
  down) down ;;
  *) sed -n '2,38p' "$0"; exit 2 ;;
esac
