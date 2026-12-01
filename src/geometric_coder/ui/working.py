"""Launch-local progress and cooperative cancellation for targeted Dash callbacks.

Scientific state and transactions remain the operation's responsibility. The
request thread doing the work is unchanged; transport requests never do inference.
"""
from __future__ import annotations

import re
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from threading import RLock
from time import monotonic
from typing import Any


class OperationCancelled(Exception):
    """An accepted cooperative cancellation, before publication."""


class WorkingBusy(RuntimeError):
    """The launch cannot admit another opted-in operation."""


class WorkingOperation:
    """One synchronous operation, owned by its executing request."""

    def __init__(
        self, controller: WorkingController, operation_id: str,
        *, progress: bool, cancellable: bool,
    ) -> None:
        self._controller = controller
        self._id = operation_id
        self._progress = progress
        self._cancellable = cancellable
        self._state = "running"
        self._stage: str | None = None
        self._completed: int | None = None
        self._total: int | None = None
        self._unit: str | None = None
        self._heartbeat = controller._clock()
        self._commit_failed = False

    def _snapshot(self) -> dict[str, Any]:
        return {
            "id": self._id, "state": self._state,
            "progress_enabled": self._progress, "cancellable": self._cancellable,
            "stage": self._stage, "completed": self._completed,
            "total": self._total, "unit": self._unit,
        }

    def _expire(self) -> None:
        if (
            self._cancellable and self._state == "running"
            and self._controller._clock() - self._heartbeat >= self._controller._lease
        ):
            self._state = "stopping"

    def _checkpoint(self) -> None:
        self._expire()
        if self._state == "stopping":
            raise OperationCancelled("Operation canceled")
        if self._state != "running":
            raise RuntimeError("Operation is no longer in its computation phase")

    def checkpoint(self) -> None:
        """Check at safe boundaries, outside atomic publication."""
        with self._controller._lock:
            self._checkpoint()

    def report(
        self, stage: str, completed: int | None = None,
        total: int | None = None, unit: str | None = None,
    ) -> None:
        """Replace the latest progress snapshot; no event queue or estimated ETA."""
        if not self._progress:
            raise RuntimeError("Progress was not enabled")
        if not isinstance(stage, str) or not stage.strip() or len(stage) > 200:
            raise ValueError("A nonempty stage of at most 200 characters is required")
        if unit is not None and (
            not isinstance(unit, str) or not unit.strip() or len(unit) > 40
        ):
            raise ValueError("Invalid progress unit")
        if completed is not None or total is not None:
            if (
                type(completed) is not int or type(total) is not int
                or not 0 <= completed <= total or total <= 0
            ):
                raise ValueError("Progress requires bounded integer counts and positive total")
        with self._controller._lock:
            self._checkpoint()
            if stage == self._stage and self._total is not None:
                if (
                    total != self._total or completed is None
                    or completed < self._completed or unit != self._unit
                ):
                    raise ValueError("Progress cannot regress or change units within a stage")
            self._stage, self._completed, self._total, self._unit = (
                stage, completed, total, unit,
            )

    @contextmanager
    def commit(self) -> Iterator[None]:
        """Arbitrate final publication versus Abort; caller owns the transaction."""
        with self._controller._lock:
            self._checkpoint()
            self._state = "committing"
        # Never hold the transport lock during a database commit or other work.
        try:
            yield
        except BaseException:
            with self._controller._lock:
                self._commit_failed = True
            raise


class WorkingController:
    """Single admission lane per app with bounded terminal snapshots, no workers."""

    def __init__(
        self, *, clock: Callable[[], float] = monotonic,
        lease: float = 60.0, terminal_ttl: float = 300.0, terminal_limit: int = 32,
    ) -> None:
        if lease <= 0 or terminal_ttl <= 0 or terminal_limit < 1:
            raise ValueError("Working controller retention limits must be positive")
        self._clock = clock
        self._lease = lease
        self._terminal_ttl = terminal_ttl
        self._terminal_limit = terminal_limit
        # A registration is an admission ticket, not a queued task. Browser
        # callbacks must consume one; expired tickets cannot execute late.
        self._pending: dict[str, tuple[float, dict[str, Any]]] = {}
        self._lock = RLock()
        self._active: WorkingOperation | None = None
        self._terminal: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()
        self._closed = False

    @staticmethod
    def _valid_id(operation_id: str) -> bool:
        return isinstance(operation_id, str) and re.fullmatch(
            r"[0-9a-f]{32}", operation_id
        ) is not None

    def _prune(self) -> None:
        now = self._clock()
        for key, (registered, snapshot) in list(self._pending.items()):
            if now - registered >= self._lease:
                del self._pending[key]
                self._terminal[key] = (now, {**snapshot, "state": "rejected"})
        while self._terminal:
            timestamp, _ = next(iter(self._terminal.values()))
            if (
                len(self._terminal) <= self._terminal_limit
                and self._clock() - timestamp < self._terminal_ttl
            ):
                break
            self._terminal.popitem(last=False)

    def _finish(self, operation: WorkingOperation, state: str) -> None:
        operation._state = state
        self._terminal[operation._id] = (self._clock(), operation._snapshot())
        self._active = None
        self._prune()

    def register(self, operation_id: str) -> dict[str, Any] | None:
        """Register a browser ticket; never enqueue or start computation."""
        if not self._valid_id(operation_id):
            return None
        with self._lock:
            self._prune()
            existing = self.status(operation_id, heartbeat=False)
            if existing is not None:
                return existing
            snapshot = {
                "id": operation_id, "state": "pending", "progress_enabled": False,
                "cancellable": False, "stage": None, "completed": None,
                "total": None, "unit": None,
            }
            if self._closed or len(self._pending) >= self._terminal_limit:
                return {**snapshot, "state": "rejected"}
            self._pending[operation_id] = (self._clock(), snapshot)
            return dict(snapshot)

    def discard_pending(self, operation_id: str) -> dict[str, Any] | None:
        """Retire an unused ticket; never detach an admitted operation."""
        with self._lock:
            self._prune()
            pending = self._pending.pop(operation_id, None)
            if pending is not None:
                self._terminal[operation_id] = (
                    self._clock(), {**pending[1], "state": "rejected"},
                )
                self._prune()
            return self.status(operation_id, heartbeat=False)

    @contextmanager
    def operation(
        self, operation_id: str, *, progress: bool = False, cancellable: bool = False,
        registered: bool = False,
    ) -> Iterator[WorkingOperation]:
        if not self._valid_id(operation_id):
            raise ValueError("Invalid working operation ID")
        with self._lock:
            self._prune()
            pending = self._pending.pop(operation_id, None)
            if (
                self._closed or self._active is not None or operation_id in self._terminal
                or (registered and pending is None)
            ):
                # Never replace an active ID's status when a duplicate is rejected.
                if pending is not None:
                    self._terminal[operation_id] = (
                        self._clock(), {**pending[1], "state": "rejected"},
                    )
                    self._prune()
                raise WorkingBusy("Another operation is running, or this request expired. Try again.")
            operation = WorkingOperation(
                self, operation_id, progress=progress, cancellable=cancellable,
            )
            self._active = operation
        try:
            yield operation
            with self._lock:
                operation._expire()
                if operation._state == "stopping":
                    raise OperationCancelled("Operation canceled")
                if operation._commit_failed:
                    raise RuntimeError("Operation publication failed")
                self._finish(operation, "succeeded")
        except OperationCancelled as error:
            with self._lock:
                accepted = operation._state == "stopping"
                self._finish(operation, "canceled" if accepted else "failed")
            if not accepted:
                raise RuntimeError("Cancellation outside an accepted precommit stop") from error
            raise
        except BaseException:
            with self._lock:
                self._finish(operation, "failed")
            raise

    def status(self, operation_id: str, *, heartbeat: bool = True) -> dict[str, Any] | None:
        if not self._valid_id(operation_id):
            return None
        with self._lock:
            self._prune()
            operation = self._active
            if operation is not None and operation._id == operation_id:
                operation._expire()
                if heartbeat:
                    operation._heartbeat = self._clock()
                return operation._snapshot()
            pending = self._pending.get(operation_id)
            if pending is not None:
                return dict(pending[1])
            terminal = self._terminal.get(operation_id)
            return dict(terminal[1]) if terminal else None

    def abort(self, operation_id: str) -> dict[str, Any] | None:
        with self._lock:
            operation = self._active
            if (
                operation is not None and operation._id == operation_id
                and operation._cancellable and operation._state == "running"
            ):
                operation._state = "stopping"
            return self.status(operation_id, heartbeat=False)

    def close(self) -> None:
        """Stop admission and signal eligible active work, never kill a thread."""
        with self._lock:
            self._closed = True
            for key in list(self._pending):
                self.discard_pending(key)
            if self._active is not None:
                self.abort(self._active._id)


def install_working_controller(app: Any) -> WorkingController:
    """Register the shared transport on a standard GeCo Dash application."""
    from flask import jsonify

    controller = WorkingController()
    app._geco_working = controller

    def response(snapshot: dict[str, Any] | None) -> Any:
        result = jsonify(snapshot if snapshot is not None else {"state": "unknown"})
        result.status_code = 200 if snapshot is not None else 404
        result.headers["Cache-Control"] = "no-store"
        return result

    @app.server.post("/_geco/working/<operation_id>/register")
    def working_register(operation_id: str) -> Any:
        return response(controller.register(operation_id))

    @app.server.post("/_geco/working/<operation_id>/discard")
    def working_discard(operation_id: str) -> Any:
        return response(controller.discard_pending(operation_id))

    @app.server.get("/_geco/working/<operation_id>")
    def working_status(operation_id: str) -> Any:
        return response(controller.status(operation_id))

    @app.server.post("/_geco/working/<operation_id>/abort")
    def working_abort(operation_id: str) -> Any:
        return response(controller.abort(operation_id))

    return controller
