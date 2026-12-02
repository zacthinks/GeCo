"""Opt-in adapter for explicit, single-click working-overlay consumers.

Keep the existing synchronous callback and capture its State at the initiating
click, before registration. No shared scientific state or execution queue.
"""
from __future__ import annotations

from contextlib import nullcontext
from functools import wraps
from typing import Any

from geometric_coder.ui.working import WorkingBusy


def working_callback(app: Any, *dependencies: Any, working_input: str | None = None, **options: Any):
    """Replace one explicit click Input with a registered request Store.

    The original function receives the request as its first argument followed
    by the captured State values, in their original order.
    """
    from dash import Input, Output, State, dcc
    from dash.exceptions import PreventUpdate

    inputs = [dep for dep in dependencies if isinstance(dep, Input)]
    selected = [dep for dep in inputs if
                (working_input is None or dep.component_id == working_input)
                and dep.component_property == "n_clicks"]
    if len(selected) != 1 or (working_input is None and len(inputs) != 1):
        raise ValueError("A working callback requires one explicit click input")
    click = selected[0]
    position = inputs.index(click)
    other_inputs = [dep for dep in inputs if dep is not click]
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
        Output(store, "data"), click,
        *[State(dep.component_id, dep.component_property) for dep in other_inputs],
        *states, prevent_initial_call=True,
    )

    def decorate(fn):
        @wraps(fn)
        def dispatch(*args):
            from dash import callback_context

            request = args[position]
            if other_inputs and callback_context.triggered_id != store:
                # Non-computational modal interactions retain their original
                # arguments and do not reuse a previous ticket.
                values = list(args)
                values[position] = 0
                return fn(*values)
            if not isinstance(request, dict):
                raise PreventUpdate
            operation_id = request.get("id")
            try:
                captured = request.get("args")
                if not isinstance(captured, list) or len(captured) != len(other_inputs) + len(states):
                    raise PreventUpdate
                values = list(captured)
                values.insert(position, request)
                return fn(*values)
            finally:
                # Validation may return before entering the operation.
                # Discard only an unused ticket, never an admitted operation.
                app._geco_working.discard_pending(operation_id)

        server_inputs = list(inputs)
        server_inputs[position] = Input(store, "data")
        app.callback(*outputs, *server_inputs, *(states if other_inputs else []), **options)(dispatch)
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
