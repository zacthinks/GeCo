"""Local server handles are informative without performing lifecycle work."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from flask import Flask

from geometric_coder.ui import app as app_module
from geometric_coder.ui import server as server_module
from geometric_coder.ui.server import GeCoServer


@pytest.mark.parametrize("device", ["cpu", "cuda:1", "mps", None])
def test_native_handle_representation_across_lifecycle(device, monkeypatch):
    app = SimpleNamespace(server=Flask(__name__))
    if device is not None:
        app._geco_execution_device = device
    server = GeCoServer(app, host="127.0.0.1", port=0)

    def assert_display(status):
        expected = (
            f"GeCoServer(url={server.url!r}, "
            f"execution_device={device!r}, status={status!r})"
        )
        with monkeypatch.context() as patch:
            # Formatting must not start/stop/wait for the listener, create
            # another app/listener, or display/open a browser.
            def unexpected(*args, **kwargs):
                pytest.fail("Formatting must not perform lifecycle or UI work")

            for method in ("start", "close", "request_close", "wait"):
                patch.setattr(server, method, unexpected)
            for method in ("start", "join"):
                patch.setattr(server._thread, method, unexpected)
            for method in ("shutdown", "server_close"):
                patch.setattr(server._http, method, unexpected)
            patch.setattr(server_module, "make_server", unexpected)
            patch.setattr(app_module, "create_app", unexpected)
            patch.setattr(app_module, "_display_local_browser_url", unexpected)
            assert str(server) == repr(server) == expected

    try:
        assert server.port > 0
        assert server.url == f"http://127.0.0.1:{server.port}/"
        assert server.execution_device == device
        assert not server.closed
        assert_display("not running")
        server.start()
        assert_display("running")
    finally:
        # Avoid blocking shutdown on an unstarted HTTP server if an earlier
        # assertion or the thread startup failed.
        if server._thread.is_alive():
            server.close()
        else:
            server._http.server_close()
    assert server.closed
    assert_display("closed")
    assert server.wait(timeout=0)


def test_native_handle_representation_after_start_and_close_failures(monkeypatch):
    http = Mock(server_port=43210)
    thread = Mock()
    thread.is_alive.return_value = False
    thread.start.side_effect = RuntimeError("thread startup failed")
    http.shutdown.side_effect = RuntimeError("shutdown failed")
    monkeypatch.setattr(server_module, "make_server", lambda *a, **kw: http)
    monkeypatch.setattr(server_module.threading, "Thread", lambda *a, **kw: thread)
    server = GeCoServer(
        SimpleNamespace(server=Flask(__name__)), host="0.0.0.0", port=0
    )

    with pytest.raises(RuntimeError, match="thread startup failed"):
        server.start()
    assert str(server) == repr(server) == (
        "GeCoServer(url='http://127.0.0.1:43210/', "
        "execution_device=None, status='not running')"
    )
    assert not server.closed
    assert thread.start.call_count == 1
    http.shutdown.assert_not_called()
    http.server_close.assert_not_called()

    with pytest.raises(RuntimeError, match="shutdown failed"):
        server.close()
    assert str(server) == repr(server) == (
        "GeCoServer(url='http://127.0.0.1:43210/', "
        "execution_device=None, status='closed')"
    )
    assert server.closed
    assert server.wait(timeout=0)
    assert http.shutdown.call_count == 1
    assert thread.start.call_count == 1
    http.server_close.assert_not_called()
