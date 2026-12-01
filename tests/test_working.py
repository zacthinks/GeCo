"""Deterministic operation lifecycle and transport regressions."""
import threading
from contextvars import ContextVar

import pytest

from geometric_coder.ui.working import OperationCancelled, WorkingBusy, WorkingController


def identity(number):
    return f"{number:032x}"


@pytest.mark.parametrize("progress,cancellable", [(False, False), (True, False),
                                                   (False, True), (True, True)])
def test_capabilities(progress, cancellable):
    controller = WorkingController()
    key = identity(1)
    with controller.operation(key, progress=progress, cancellable=cancellable) as operation:
        if progress:
            operation.report("Load")
            operation.report("Load", 0, 2, "items")
            operation.report("Load", 1, 2, "items")
            for counts in [(0, 2), (1, 3), (3, 2), (True, 2), (1, None)]:
                with pytest.raises(ValueError):
                    operation.report("Load", *counts, "items")
            operation.report("Score", 0, 4, "batches")
        else:
            with pytest.raises(RuntimeError):
                operation.report("Load")
        snapshot = controller.status(key)
        assert snapshot["progress_enabled"] is progress
        assert snapshot["cancellable"] is cancellable
        assert snapshot["completed"] == (0 if progress else None)
        if not cancellable:
            assert controller.abort(key)["state"] == "running"
        operation.checkpoint()
    assert controller.status(key)["state"] == "succeeded"
    assert controller.abort(key)["state"] == "succeeded"


def test_cancel_before_commit_and_repeated_abort():
    controller = WorkingController()
    key = identity(1)
    published = []
    with pytest.raises(OperationCancelled):
        with controller.operation(key, cancellable=True) as operation:
            assert controller.abort(key)["state"] == "stopping"
            assert controller.abort(key)["state"] == "stopping"
            with operation.commit():
                published.append(1)
    assert not published
    assert controller.status(key)["state"] == "canceled"
    with controller.operation(identity(2)):
        assert controller.abort(key)["state"] == "canceled"


def test_commit_wins_race_and_transport_remains_responsive():
    controller = WorkingController()
    entered, release = threading.Event(), threading.Event()
    errors = []
    key = identity(1)

    def compute():
        try:
            with controller.operation(key, cancellable=True) as operation:
                with operation.commit():
                    entered.set()
                    assert release.wait(5)
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=compute)
    thread.start()
    try:
        assert entered.wait(5)
        assert controller.abort(key)["state"] == "committing"
        with pytest.raises(WorkingBusy):
            with controller.operation(identity(2)):
                pass
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive() and not errors
    assert controller.status(key)["state"] == "succeeded"


def test_cancel_readonly_at_exit_and_failure_after_commit():
    controller = WorkingController()
    with pytest.raises(OperationCancelled):
        with controller.operation(identity(1), cancellable=True):
            controller.abort(identity(1))
    with pytest.raises(ValueError):
        with controller.operation(identity(2), cancellable=True) as operation:
            with operation.commit():
                pass
            raise ValueError("post-publication error")
    assert controller.status(identity(2))["state"] == "failed"
    with pytest.raises(RuntimeError):
        with controller.operation(identity(3), cancellable=True) as operation:
            with operation.commit():
                raise OperationCancelled("not an accepted Abort")
    assert controller.status(identity(3))["state"] == "failed"


def test_expiry_isolation_retention_and_close():
    now = [0.0]
    controller = WorkingController(clock=lambda: now[0], lease=10,
                                   terminal_ttl=20, terminal_limit=2)
    other = WorkingController()
    with pytest.raises(OperationCancelled):
        with controller.operation(identity(1), cancellable=True) as operation:
            with other.operation(identity(1)):
                assert other.status(identity(1))["state"] == "running"
            assert controller.status(identity(99)) is None
            now[0] = 8
            controller.status(identity(1))
            now[0] = 17
            operation.checkpoint()
            now[0] = 18
            assert controller.status(identity(1))["state"] == "stopping"
            operation.checkpoint()
    for key in (2, 3):
        with controller.operation(identity(key)):
            pass
    assert controller.status(identity(1)) is None
    with pytest.raises(WorkingBusy):
        with controller.operation(identity(3)):
            pass
    now[0] += 20
    assert controller.status(identity(3)) is None
    with pytest.raises(OperationCancelled):
        with controller.operation(identity(4), cancellable=True) as operation:
            controller.close()
            operation.checkpoint()
    with pytest.raises(WorkingBusy):
        with controller.operation(identity(5)):
            pass


def test_existing_execution_context_and_transport():
    from types import SimpleNamespace

    from flask import Flask

    from geometric_coder.ui.working import install_working_controller

    app = SimpleNamespace(server=Flask(__name__))
    controller = install_working_controller(app)
    context = ContextVar("request context", default=None)
    context.set("selected device")
    key = identity(1)
    with pytest.raises(OperationCancelled):
        with controller.operation(key, cancellable=True) as operation:
            assert context.get() == "selected device"
            with app.server.test_client() as client:
                route = f"/_geco/working/{key}"
                response = client.get(route)
                assert response.json["state"] == "running"
                assert response.headers["Cache-Control"] == "no-store"
                assert client.get("/_geco/working/invalid").status_code == 404
                assert client.get(route + "/abort").status_code == 405
                assert client.post(route + "/abort").json["state"] == "stopping"
            operation.checkpoint()


def test_browser_tickets_delayed_admission_expiry_and_rejection():
    now = [0.0]
    controller = WorkingController(clock=lambda: now[0], lease=60)
    first, second, expired, unused = map(identity, (11, 12, 13, 14))
    assert controller.register(first)["state"] == "pending"
    now[0] = 11
    assert controller.status(first)["state"] == "pending"
    with controller.operation(first, cancellable=True, registered=True):
        assert controller.register(second)["state"] == "pending"
        with pytest.raises(WorkingBusy):
            with controller.operation(second, registered=True):
                pass
        assert controller.status(second)["state"] == "rejected"
        with pytest.raises(WorkingBusy):
            with controller.operation(first, registered=True):
                pass
        assert controller.discard_pending(first)["state"] == "running"
        assert controller.status(first)["state"] == "running"
    assert controller.register(expired)["state"] == "pending"
    now[0] += 60
    assert controller.status(expired)["state"] == "rejected"
    with pytest.raises(WorkingBusy):
        with controller.operation(expired, registered=True):
            pass
    assert controller.register(unused)["state"] == "pending"
    assert controller.discard_pending(unused)["state"] == "rejected"
    with pytest.raises(WorkingBusy):
        with controller.operation(unused, registered=True):
            pass


def test_registered_terminal_eviction_does_not_allow_late_admission():
    now = [0.0]
    controller = WorkingController(clock=lambda: now[0], terminal_ttl=5)
    key = identity(1)
    controller.register(key)
    with controller.operation(key, registered=True):
        assert controller.status(key)["state"] == "running"
    now[0] = 6
    assert controller.status(key) is None
    with pytest.raises(WorkingBusy):
        with controller.operation(key, registered=True):
            pass
    next_key = identity(2)
    controller.register(next_key)
    with controller.operation(next_key, registered=True):
        pass
