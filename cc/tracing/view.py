"""Built-in trace viewer — lightweight web UI for recent traces.

Uses FastAPI to serve a simple HTML page that displays trace trees
from the InMemorySpanExporter. No external dependencies beyond what
CC already has.

Start: uv run python -m cc.tracing.view
       → opens http://localhost:8888

Only works when CC_TRACING_EXPORTER=genai (InMemorySpanExporter mode).
For production, use Grafana + Tempo instead.
"""

from __future__ import annotations

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)

_HOST = "127.0.0.1"
_PORT = 8888


def _get_spans() -> list[dict[str, Any]]:
    """Get spans from InMemorySpanExporter."""
    try:
        from cc.tracing.genai import get_collected_spans
        otel_spans = get_collected_spans()
    except Exception:
        return []

    result = []
    for s in otel_spans:
        try:
            result.append({
                "trace_id": format(s.context.trace_id, "032x") if hasattr(s, "context") else "",
                "span_id": format(s.context.span_id, "016x") if hasattr(s, "context") else "",
                "parent_span_id": format(s.parent.span_id, "016x") if hasattr(s, "parent") and s.parent else "",
                "name": s.name,
                "start_time": s.start_time.isoformat() if hasattr(s, "start_time") and s.start_time else "",
                "end_time": s.end_time.isoformat() if hasattr(s, "end_time") and s.end_time else "",
                "attributes": dict(s.attributes) if hasattr(s, "attributes") and s.attributes else {},
                "status": {"code": str(s.status.status_code)} if hasattr(s, "status") else {},
            })
        except Exception:
            continue
    return result


def _get_custom_spans() -> list[dict[str, Any]]:
    """Get custom SpanContext spans from exporters."""
    result = []
    try:
        from cc.tracing.span import _exporters
        if _exporters:
            for exp in _exporters:
                if hasattr(exp, "_spans"):
                    result.extend(exp._spans)
    except Exception:
        pass
    return result


def _build_html() -> str:
    """Return the single-page HTML for the trace viewer."""
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>CC Trace Viewer</title>
<style>
body { font-family: 'Consolas', 'Monaco', monospace; margin: 20px; background: #1a1a2e; color: #e0e0e0; }
h1 { color: #00d4ff; }
.trace-list { margin: 20px 0; }
.trace-item { padding: 8px 12px; margin: 4px 0; background: #16213e; border-radius: 4px; cursor: pointer; }
.trace-item:hover { background: #1a3a5c; }
.span-tree { margin: 10px 0; padding-left: 20px; border-left: 2px solid #00d4ff; }
.span-node { padding: 6px 10px; margin: 4px 0; background: #0f3460; border-radius: 3px; }
.span-name { color: #00d4ff; font-weight: bold; }
.span-duration { color: #e94560; margin-left: 10px; }
.attrs { margin-top: 4px; font-size: 0.85em; color: #a0a0a0; }
.attr-key { color: #ffc107; }
.attr-val { color: #4ecca3; }
#detail { display: none; margin-top: 20px; }
.back { color: #00d4ff; cursor: pointer; margin-bottom: 10px; }
</style>
</head>
<body>
<h1>CC Trace Viewer</h1>
<div id="list" class="trace-list"></div>
<div id="detail">
  <div class="back" onclick="showList()">&#8592; Back to list</div>
  <div id="spans"></div>
</div>
<script>
let traces = [];
async function load() {
  const res = await fetch('/api/traces');
  traces = await res.json();
  renderList();
}
function renderList() {
  const el = document.getElementById('list');
  const byTrace = {};
  traces.forEach(s => {
    if (!byTrace[s.trace_id]) byTrace[s.trace_id] = [];
    byTrace[s.trace_id].push(s);
  });
  el.innerHTML = Object.entries(byTrace).map(([tid, spans]) => {
    const root = spans.find(s => !s.parent_span_id) || spans[0];
    const name = root ? root.name : tid.slice(0,16);
    const n = spans.length;
    return `<div class="trace-item" onclick="showTrace('${tid}')">${name} (${n} spans)</div>`;
  }).join('');
}
function showTrace(tid) {
  const spans = traces.filter(s => s.trace_id === tid);
  document.getElementById('list').style.display = 'none';
  document.getElementById('detail').style.display = 'block';
  const el = document.getElementById('spans');
  el.innerHTML = renderTree(spans, '');
}
function showList() {
  document.getElementById('list').style.display = 'block';
  document.getElementById('detail').style.display = 'none';
}
function renderTree(spans, parentId) {
  const children = spans.filter(s => s.parent_span_id === parentId);
  if (!children.length) return '';
  return '<div class="span-tree">' + children.map(s => {
    const dur = s.start_time && s.end_time
      ? ((new Date(s.end_time) - new Date(s.start_time)) / 1000).toFixed(3) + 's'
      : '';
    const attrs = Object.entries(s.attributes || {}).map(([k,v]) =>
      `<span class="attr-key">${k}</span>=<span class="attr-val">${v}</span>`
    ).join(' ');
    return `<div class="span-node">
      <span class="span-name">${s.name}</span>
      <span class="span-duration">${dur}</span>
      <div class="attrs">${attrs}</div>
      ${renderTree(spans, s.span_id)}
    </div>`;
  }).join('') + '</div>';
}
load();
</script>
</body>
</html>"""


def create_app() -> Any:
    """Create the FastAPI app for the trace viewer."""
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse, JSONResponse

    app = FastAPI(title="CC Trace Viewer")

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return _build_html()

    @app.get("/api/traces")
    async def get_traces():
        spans = _get_spans()
        return JSONResponse(content=spans)

    return app


def main() -> None:
    """Start the trace viewer server."""
    try:
        import uvicorn
    except ImportError:
        print("Error: uvicorn not installed. Install with: pip install uvicorn")
        return

    app = create_app()
    print(f"CC Trace Viewer starting on http://{_HOST}:{_PORT}")
    print("Set CC_TRACING_EXPORTER=genai to collect traces, then view them here.")
    uvicorn.run(app, host=_HOST, port=_PORT)


if __name__ == "__main__":
    main()
