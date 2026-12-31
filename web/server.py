"""FastAPI server (with automatic stdlib HTTP fallback) for Computational Linear Algebra Lab.

Launch with Uvicorn in Codespaces / production:
    uvicorn web.server:app --reload --host 0.0.0.0 --port 8000

Or launch directly via CLI:
    linalg serve --port 8000
"""

from __future__ import annotations

import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from web.api_handlers import ROUTE_DISPATCH, handle_health

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_fastapi_app():
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    application = FastAPI(
        title="Computational Linear Algebra Laboratory API",
        description="Scientific computing REST API + Plotly/KaTeX workbench.",
        version="1.0.0",
    )

    if STATIC_DIR.exists():
        application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @application.get("/", include_in_schema=False)
    def serve_index():
        return FileResponse(STATIC_DIR / "index.html")

    @application.get("/api/health")
    def api_health() -> dict[str, Any]:
        return handle_health()

    def _make_endpoint(handler):
        def _endpoint(payload: dict[str, Any]) -> dict[str, Any]:
            try:
                return handler(payload)
            except (ValueError, ZeroDivisionError, RuntimeError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        return _endpoint

    for route_path, handler_fn in ROUTE_DISPATCH.items():
        application.add_api_route(
            route_path,
            _make_endpoint(handler_fn),
            methods=["POST"],
            name=handler_fn.__name__,
        )

    return application


try:
    app = create_fastapi_app()
except ImportError:
    app = None


def run_stdlib_server(host: str = "0.0.0.0", port: int = 8000) -> None:
    """Zero-dependency HTTP server fallback when FastAPI/Uvicorn is not installed."""

    class LabRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/api/health":
                self._send_json(200, handle_health())
                return
            rel = (
                "index.html"
                if self.path in ("/", "")
                else self.path.removeprefix("/static/").lstrip("/")
            )
            target = (STATIC_DIR / rel).resolve()
            if not str(target).startswith(str(STATIC_DIR.resolve())) or not target.is_file():
                self.send_error(404, "Not Found")
                return
            ctype, _ = mimetypes.guess_type(str(target))
            data = target.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", ctype or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self) -> None:  # noqa: N802
            handler = ROUTE_DISPATCH.get(self.path)
            if handler is None:
                self._send_json(404, {"detail": f"Unknown endpoint: {self.path}"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8"))
                self._send_json(200, handler(payload))
            except Exception as exc:
                self._send_json(400, {"detail": str(exc)})

    server = ThreadingHTTPServer((host, port), LabRequestHandler)
    print(f"Serving Computational Linear Algebra Lab (stdlib fallback) at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


def launch_server(host: str = "0.0.0.0", port: int = 8000, reload: bool = False) -> None:
    try:
        import uvicorn

        uvicorn.run("web.server:app", host=host, port=port, reload=reload)
    except ImportError:
        run_stdlib_server(host=host, port=port)


if __name__ == "__main__":
    launch_server()
