"""HybPath demo backend: a dependency-free JSON API over real inference traces.

The default serving mode replays held-out traces produced by the full
Qwen2.5-3B-Instruct + BGE + search + hop-wise calibrated reranker pipeline.
It is deliberately labelled as an evidence replay in the UI.  The API does
not invent answers: every answer card, path, score and confidence comes from
the persisted, auditable trace bundle.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / "static"


def make_handler(cache: dict):
    examples = {row["qid"]: row for row in cache["examples"]}

    class Handler(BaseHTTPRequestHandler):
        server_version = "HybPathDemo/1.0"

        def log_message(self, fmt, *args):
            return

        def _send(self, code: int, payload: dict | bytes, content_type: str = "application/json; charset=utf-8"):
            if isinstance(payload, dict):
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            else:
                body = payload
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path
            if path == "/api/health":
                self._send(200, {
                    "status": "ok",
                    "mode": cache.get("mode", "heldout-trace-replay"),
                    "mode_label": cache.get("mode_label", "离线证据回放"),
                    "examples": len(examples),
                    "threshold": cache.get("threshold"),
                    "trace_digest": cache.get("trace_digest"),
                })
                return
            if path == "/api/examples":
                items = [
                    {k: row[k] for k in ("qid", "hop", "question", "title", "kind") if k in row}
                    for row in cache["examples"]
                ]
                self._send(200, {"examples": items, "threshold": cache.get("threshold"), "overview": cache.get("overview", {})})
                return
            if path in ("/", "/index.html"):
                path = "/index.html"
            rel = path.lstrip("/")
            if ".." in Path(rel).parts:
                self._send(404, {"error": "not found"})
                return
            target = (STATIC / rel).resolve()
            if STATIC.resolve() not in target.parents and target != STATIC.resolve():
                self._send(404, {"error": "not found"})
                return
            if not target.is_file():
                self._send(404, {"error": "not found"})
                return
            ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
                ctype += "; charset=utf-8"
            self._send(200, target.read_bytes(), ctype)

        def do_POST(self):
            if urlparse(self.path).path != "/api/query":
                self._send(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 100_000:
                    raise ValueError("invalid content length")
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                qid = str(payload.get("qid", ""))
                question = str(payload.get("question", "")).strip()
                row = examples.get(qid)
                if row is None and question:
                    row = next((r for r in examples.values() if r["question"] == question), None)
                if row is None:
                    self._send(404, {
                        "error": "本演示实例处于离线证据回放模式，仅支持左侧示例问题。",
                        "hint": "使用 --cache 加载本机自建的轨迹包，或查看 README 的在线推理扩展说明。",
                    })
                    return
                time.sleep(0.48)  # interface pacing only; no model computation is claimed here
                self._send(200, {"mode": cache.get("mode_label"), "record": row})
            except Exception as exc:
                self._send(400, {"error": str(exc)})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--cache", default=str(ROOT / "artifacts" / "demo" / "demo_cache.json"))
    args = parser.parse_args()
    with open(args.cache, encoding="utf-8") as handle:
        cache = json.load(handle)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(cache))
    print(f"HybPath demo: http://{args.host}:{args.port}  mode={cache.get('mode_label')}  examples={len(cache['examples'])}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
