"""Opt-in adapter for explicit, single-click working-overlay consumers.

Keep the existing synchronous callback and capture its State at the initiating
click, before registration. No shared scientific state or execution queue.
"""
from __future__ import annotations

from contextlib import nullcontext
from functools import wraps
from typing import Any

from geometric_coder.ui.working import WorkingBusy


def working_callback(app: Any, *dependencies: Any, **options: Any):
    """Replace one explicit click Input with a registered request Store.

    The original function receives the request as its first argument followed
    by the captured State values, in their original order.
    """
    from dash import Input, Output, State, dcc
    from dash.exceptions import PreventUpdate

    inputs = [dep for dep in dependencies if isinstance(dep, Input)]
    if len(inputs) != 1 or inputs[0].component_property != "n_clicks":
        raise ValueError("A working callback requires one explicit click input")
    click = inputs[0]
    states = [dep for dep in dependencies if isinstance(dep, State)]
    outputs = [dep for dep in dependencies if isinstance(dep, Output)]
    store = f"{click.component_id}-working-request"
    app.layout.children[0].children.append(dcc.Store(id=store))
    app.clientside_callback(
        """async function(click, ...args) {
            if (!click) return window.dash_clientside.no_update;
            const id = await window.gecoWorking.start();
            if (!id) return window.dash_clientside.no_update;
            return {id, click, args};
        }""",
        Output(store, "data"), click, *states, prevent_initial_call=True,
    )

    def decorate(fn):
        @wraps(fn)
        def dispatch(request):
            if not isinstance(request, dict):
                raise PreventUpdate
            operation_id = request.get("id")
            try:
                if not isinstance(request.get("args"), list) or len(request["args"]) != len(states):
                    raise PreventUpdate
                return fn(request, *request["args"])
            finally:
                # Validation may return before entering the operation.
                # Discard only an unused ticket, never an admitted operation.
                app._geco_working.discard_pending(operation_id)

        app.callback(*outputs, Input(store, "data"), **options)(dispatch)
        return fn

    return decorate


def consumer_operation(app: Any, request: Any, *, cancellable: bool = False):
    """Direct callback invocations retain their existing synchronous behavior."""
    if not isinstance(request, dict):
        return nullcontext(None)
    operation_id = request.get("id")
    if not app._geco_working._valid_id(operation_id):
        raise WorkingBusy("Invalid operation request. Try again.")
    return app._geco_working.operation(
        operation_id, progress=True, cancellable=cancellable, registered=True,
    )


def progress_kwargs(operation: Any) -> dict[str, Any]:
    """Only pass the optional reporter to a real opted-in operation."""
    return {"progress": operation.report} if operation is not None else {}
