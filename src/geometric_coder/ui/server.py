"""Explicit lifecycle for GeCo's local Dash HTTP server.

The server is independently closeable: closing the browser UI does not terminate
the notebook kernel or the project object that launched it.
"""
from __future__ import annotations

import threading
from typing import Any

from werkzeug.serving import make_server


class GeCoServer:
    """One bound GeCo HTTP listener, controllable from UI or Python."""

    def __init__(self, app: Any, *, host: str, port: int) -> None:
        try:
            self._http = make_server(host, port, app.server, threaded=True)
        except SystemExit as exc:
            # Werkzeug may raise SystemExit on EADDRINUSE. Do not kill a
            # caller's Jupyter kernel because the requested port is occupied.
            raise OSError(
                f"Could not start GeCo at {host}:{port}. "
                "The port may already be in use."
            ) from exc
        self._host = host
        self._execution_device = getattr(app, "_geco_execution_device", None)
        self._thread = threading.Thread(
            target=self._http.serve_forever,
            name=f"geco-server-{self._http.server_port}",
            daemon=True,
        )
        self._close_lock = threading.Lock()
        self._closed = False
        self._closed_event = threading.Event()

        @app.server.post("/_geco/close")
        def _close_geco() -> Any:
            from flask import jsonify

            self.request_close()
            return jsonify({"status": "closing"})

    @property
    def execution_device(self) -> str | None:
        """Resolved immutable device chosen when this listener was created."""
        return self._execution_device

    @property
    def port(self) -> int:
        """Actual bound port; also works with explicit port=0."""
        return int(self._http.server_port)

    @property
    def url(self) -> str:
        from geometric_coder.ui.app import _local_browser_url

        return _local_browser_url(self._host, self.port)

    @property
    def closed(self) -> bool:
        return self._closed

    def _representation_state(self) -> str:
        if self.closed:
            return "closed"
        return "running" if self._thread.is_alive() else "not running"

    def __str__(self) -> str:
        device = self.execution_device
        return (
            f"GeCoServer at {self.url} "
            f"(device={device if device is not None else 'unknown'}, "
            f"state={self._representation_state()})"
        )

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(url={self.url!r}, "
            f"execution_device={self.execution_device!r}, "
            f"state={self._representation_state()!r})"
        )

    def start(self) -> GeCoServer:
        if not self._closed and not self._thread.is_alive():
            self._thread.start()
        return self

    def close(self) -> None:
        """Stop the server without stopping Python or closing its data project."""
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        try:
            self._http.shutdown()
            self._http.server_close()
            if self._thread.is_alive() and threading.current_thread() is not self._thread:
                self._thread.join(timeout=5.0)
        finally:
            self._closed_event.set()

    def request_close(self) -> None:
        """Let the browser receive its response before terminating its server."""
        timer = threading.Timer(0.6, self.close)
        timer.name = f"geco-close-{self.port}"
        timer.daemon = True
        timer.start()

    def wait(self, timeout: float | None = None) -> bool:
        """Block until the server closes, or until timeout if provided."""
        return self._closed_event.wait(timeout)

    def __enter__(self) -> GeCoServer:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
