# Graphify (graphifyy 0.9.108) offline code-graph builder + read-only MCP server for
# SWE-Atlas QA CodeRAG. requirements.txt is the full pinned set for
# graphifyy[mcp,sql,terraform]==0.9.108 (pip freeze of a clean install).
FROM python:3.12.16-slim-trixie@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b
WORKDIR /opt/graphify
COPY requirements.txt ./
RUN pip install --no-cache-dir --no-deps --root-user-action=ignore -r requirements.txt \
 && pip check
COPY serve-graphify.py mcp-check-graphify.py ./
ENV GRAPHIFY_QUERY_LOG_DISABLE=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
# Default: serve graphify-out/graph.json under the working directory on :8000 (/mcp, /healthz).
CMD ["python", "/opt/graphify/serve-graphify.py", "--graph", "graphify-out/graph.json"]
