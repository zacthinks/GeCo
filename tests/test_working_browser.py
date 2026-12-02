"""Real standard Dash overlay, independent HTTP Abort and actual CPU work."""
from __future__ import annotations

import hashlib
import threading
from time import monotonic

import pandas as pd
import pytest


def test_working_overlay_browser(tmp_path):
    playwright = pytest.importorskip("playwright.sync_api")
    from dash import Input, Output, State, dcc, html
    from geometric_coder import CountGeometry, GeometricCoder
    from geometric_coder.runtime_device import current_device
    from geometric_coder.ui.app import create_app
    from geometric_coder.ui.server import GeCoServer
    from geometric_coder.ui.working import OperationCancelled, WorkingBusy

    project = GeometricCoder.create(
        project_dir=tmp_path / "working.geco",
        data=pd.DataFrame({"row_id": [0, 1], "text": ["clear words", "other words"]}),
        keys=["row_id"], text="text", metadata=[],
        geometries={"lexical": CountGeometry(lemmatize=False, weighting="tfidf")},
    )
    app = create_app(project, device="cpu")
    loading = app.layout.children[0]
    loading.target_components = {**loading.target_components, "working-test-result": "children"}
    loading.children.append(html.Div([
        dcc.RadioItems(id="working-test-mode", options=[
            {"label": mode, "value": mode}
            for mode in ("legacy", "progress", "cancel", "both", "commit", "fast", "error")
        ], value="legacy", inline=True),
        html.Button("Run fixture", id="working-test-run"),
        html.Button("Other action", id="working-test-other"),
        dcc.Store(id="working-test-request"),
        html.Div(id="working-test-result"),
    ], style={"position": "fixed", "bottom": "5px", "left": "5px",
               "zIndex": 10000, "background": "white", "padding": "8px"}))
    app.clientside_callback(
        """async function(click, mode) {
          if (!click) return window.dash_clientside.no_update;
          const id = mode === "legacy" ? null : await window.gecoWorking.start();
          if (mode !== "legacy" && !id) return window.dash_clientside.no_update;
          return {mode: mode, click: click, id: id};
        }""",
        Output("working-test-request", "data"), Input("working-test-run", "n_clicks"),
        State("working-test-mode", "value"), prevent_initial_call=True,
    )
    release = threading.Event()
    computation_started = threading.Event()
    checkpoint_gate = threading.Event()
    commit_gate = threading.Event()
    commit_started = threading.Event()
    published = []
    ids = []

    def work(operation=None):
        assert current_device() == "cpu"
        if operation is not None and mode in ("progress", "both", "commit"):
            operation.report("Computing", 0, 2, "batches")
        # Actual repeatedly executed native CPU kernels until the browser releases
        # the gate. Timeout prevents a stranded fixture on assertion failure.
        deadline = monotonic() + 20
        hashlib.pbkdf2_hmac("sha256", b"fixture", b"salt", 100000)
        if operation is not None and mode in ("progress", "both", "commit"):
            operation.report("Computing", 1, 2, "batches")
        computation_started.set()
        while not release.is_set():
            if operation is not None and checkpoint_gate.is_set():
                operation.checkpoint()
            assert monotonic() < deadline
            hashlib.pbkdf2_hmac("sha256", b"fixture", b"salt", 100000)
        if operation is not None and mode in ("progress", "both", "commit"):
            operation.report("Computing", 2, 2, "batches")

    @app.callback(Output("working-test-result", "children"),
                  Input("working-test-request", "data"), prevent_initial_call=True)
    def run(request):
        nonlocal mode
        mode = request["mode"]
        ids.append(request["id"])
        if mode == "legacy":
            work()
            return f"{request['click']}:done"
        try:
            with app._geco_working.operation(
                request["id"], progress=mode in ("progress", "both", "commit"),
                cancellable=mode in ("cancel", "both", "commit"), registered=True,
            ) as operation:
                if mode == "error":
                    raise ValueError("controlled failure")
                if mode != "fast":
                    work(operation)
                with operation.commit():
                    if mode == "commit":
                        commit_started.set()
                        assert commit_gate.wait(10)
                    published.append(request["id"])
        except OperationCancelled:
            return f"{request['click']}:canceled"
        except WorkingBusy:
            return f"{request['click']}:busy"
        except ValueError:
            return f"{request['click']}:failed"
        return f"{request['click']}:done"

    mode = "legacy"
    with GeCoServer(app, host="127.0.0.1", port=0).start() as server:
        with playwright.sync_playwright() as runner:
            browser = runner.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 1000},
                                    reduced_motion="reduce")
            page.set_default_timeout(10000)
            page.set_default_navigation_timeout(10000)
            overlay = page.locator(".geco-working-overlay")
            abort = page.locator(".geco-working-abort")
            bar = page.locator(".geco-working-progress")
            try:
                page.goto(server.url)
                page.locator("#working-test-run").wait_for(state="visible")
                overlay.wait_for(state="hidden")
                # Two starts during the registration round trip must mint only
                # one ticket. Exercise real Loading visibility transitions before
                # admission, then correlate cleanup with the unused ticket ID.
                ticket, duplicate = page.evaluate(
                    "async () => Promise.all([gecoWorking.start(), gecoWorking.start()])"
                )
                assert ticket and duplicate is None
                assert app._geco_working.status(ticket)["state"] == "pending"
                page.evaluate("dash_clientside.set_props('global-working-indicator', {display: 'show'})")
                playwright.expect(page.locator(".geco-working-stage")).to_contain_text("Waiting")
                page.evaluate("dash_clientside.set_props('global-working-indicator', {display: 'hide'})")
                overlay.wait_for(state="hidden")
                assert page.evaluate("async () => await gecoWorking.start()") is None
                assert app._geco_working.status(ticket)["state"] == "pending"
                page.evaluate("(id) => gecoWorking.finish(id)", ticket)
                assert app._geco_working.status(ticket)["state"] == "rejected"
                page.wait_for_function("!gecoWorking.busy")
                page.evaluate("dash_clientside.set_props('global-working-indicator', {display: 'auto'})")

                for click, choice in enumerate(("legacy", "progress", "cancel", "both", "commit", "fast", "error"), 1):
                    print(f"Working overlay case: {choice}", flush=True)
                    release.clear()
                    checkpoint_gate.clear()
                    computation_started.clear()
                    commit_gate.clear()
                    commit_started.clear()
                    page.wait_for_function("!gecoWorking.busy")
                    page.locator("#working-test-mode").get_by_text(choice, exact=True).click()
                    page.locator("#working-test-run").click()
                    if choice in ("fast", "error"):
                        playwright.expect(page.locator("#working-test-result")).to_have_text(
                            f"{click}:done" if choice == "fast" else f"{click}:failed", timeout=10000
                        )
                        overlay.wait_for(state="hidden")
                        continue
                    assert computation_started.wait(10)
                    overlay.wait_for(state="visible", timeout=10000)
                    assert page.locator(".geco-working-gecko").evaluate(
                        "(node) => getComputedStyle(node).animationName"
                    ) == "none"
                    if choice in ("progress", "both", "commit"):
                        playwright.expect(bar).to_be_visible()
                        playwright.expect(bar).to_have_attribute("value", "1")
                    else:
                        playwright.expect(bar).not_to_be_visible()
                    if choice in ("cancel", "both", "commit"):
                        playwright.expect(abort).to_be_visible()
                        # The guarded start must not replace the admitted identity.
                        assert page.evaluate("async () => await window.gecoWorking.start()") is None
                        assert app._geco_working.status(ids[-1], heartbeat=False)["state"] == "running"
                        held = []
                        if choice == "both":
                            # Gate one real GET response at the browser fetch
                            # boundary instead of retaining a one-shot Playwright
                            # route after its handler has returned. Its payload
                            # must predate Abort; subsequent GETs are untouched.
                            page.evaluate("""id => {
                                const original = window.fetch;
                                const gate = {snapshot: null, release: null};
                                window.workingTestStale = gate;
                                window.fetch = async function(input, init) {
                                    if (String(input) !== '/_geco/working/' + id) {
                                        return original.call(this, input, init);
                                    }
                                    window.fetch = original;
                                    const response = await original.call(this, input, init);
                                    gate.snapshot = await response.clone().json();
                                    await new Promise(resolve => { gate.release = resolve; });
                                    return response;
                                };
                            }""", ids[-1])
                            page.wait_for_function(
                                "Boolean(window.workingTestStale?.release)", timeout=3000
                            )
                            assert page.evaluate(
                                "window.workingTestStale.snapshot.state"
                            ) == "running"
                        pattern = "**/_geco/working/*/abort"
                        page.route(pattern, lambda route: held.append(route))
                        assert page.locator("#working-test-other").evaluate(
                            "(node) => Boolean(node.closest('[inert]'))"
                        )
                        page.keyboard.press("Tab")
                        playwright.expect(abort).to_be_focused()
                        with page.expect_request(pattern):
                            page.keyboard.press("Enter")
                        playwright.expect(page.locator(".geco-working-stage")).to_contain_text(
                            "awaiting confirmation"
                        )
                        playwright.expect(abort).to_be_disabled()
                        assert app._geco_working.status(ids[-1], heartbeat=False)["state"] == "running"
                        deadline = monotonic() + 3
                        while not held:
                            assert monotonic() < deadline, "Abort route was not intercepted"
                            page.wait_for_timeout(20)
                        assert len(held) == 1
                        if choice == "commit":
                            # Commit wins while the Abort request is still in flight.
                            release.set()
                            assert commit_started.wait(5)
                            held[0].continue_()
                            page.unroute(pattern)
                            playwright.expect(page.locator(".geco-working-stage")).to_contain_text("Finishing")
                            playwright.expect(abort).to_be_disabled()
                            assert app._geco_working.status(ids[-1], heartbeat=False)["state"] == "committing"
                            commit_gate.set()
                            expected = "done"
                        else:
                            if choice == "both":
                                # The POST really reaches the server; only its
                                # response is lost. Deliver the stale GET afterward.
                                response = held[0].fetch(timeout=2000)
                                assert response.json()["state"] == "stopping"
                            held[0].abort()
                            page.unroute(pattern)
                            if choice == "cancel":
                                playwright.expect(page.locator(".geco-working-stage")).to_contain_text(
                                    "Cancellation not confirmed"
                                )
                                playwright.expect(abort).to_have_text("Retry Abort")
                                abort.click()
                            else:
                                page.evaluate("window.workingTestStale.release()")
                            playwright.expect(page.locator(".geco-working-stage")).to_contain_text("Stopping")
                            playwright.expect(abort).to_be_disabled()
                            playwright.expect(overlay).to_be_visible()
                            assert app._geco_working.status(ids[-1], heartbeat=False)["state"] == "stopping"
                            checkpoint_gate.set()
                            expected = "canceled"
                    else:
                        playwright.expect(abort).not_to_be_visible()
                        release.set()
                        expected = "done"
                    playwright.expect(page.locator("#working-test-result")).to_have_text(
                        f"{click}:{expected}", timeout=10000
                    )
                    overlay.wait_for(state="hidden")
                    if choice != "legacy":
                        assert (ids[-1] in published) == (expected == "done")
                        assert app._geco_working.status(ids[-1])["state"] == (
                            "canceled" if expected == "canceled" else "succeeded"
                        )
                    if choice != "legacy":
                        playwright.expect(page.locator("#working-test-run")).to_be_focused()
                    assert not page.locator("#working-test-other").evaluate(
                        "(node) => Boolean(node.closest('[inert]'))"
                    )
                page.wait_for_function("!gecoWorking.busy")
                # Busy admission must reject this ticket, not the actual owner.
                foreign_id = "f" * 32
                with app._geco_working.operation(foreign_id):
                    page.locator("#working-test-mode").get_by_text("both", exact=True).click()
                    page.locator("#working-test-run").click()
                    playwright.expect(page.locator("#working-test-result")).to_have_text(f"{click + 1}:busy")
                    assert app._geco_working.status(foreign_id)["state"] == "running"
                    assert app._geco_working.status(ids[-1])["state"] == "rejected"
                    page.wait_for_function("!gecoWorking.busy")
                # Terminal retention can expire during browser suspension or
                # lost transport. Hold real status polling while a real
                # operation completes, then advance the controller clock.
                page.locator("#working-test-mode").get_by_text("progress", exact=True).click()
                release.clear()
                checkpoint_gate.clear()
                computation_started.clear()
                page.locator("#working-test-run").click()
                assert computation_started.wait(10)
                playwright.expect(bar).to_have_attribute("value", "1")
                expired_id = ids[-1]
                page.evaluate("""id => {
                    const original = window.fetch;
                    window.workingTestRestoreFetch = () => { window.fetch = original; };
                    window.fetch = (input, init) => String(input) === '/_geco/working/' + id
                        ? Promise.reject(new Error('simulated outage'))
                        : original.call(window, input, init);
                }""", expired_id)
                release.set()
                playwright.expect(page.locator("#working-test-result")).to_have_text(f"{click + 2}:done")
                overlay.wait_for(state="hidden")
                controller = app._geco_working
                original_clock = controller._clock
                try:
                    with controller._lock:
                        controller._clock = lambda: original_clock() + 301
                        assert controller.status(expired_id) is None
                    assert page.evaluate("gecoWorking.busy")
                    page.evaluate("window.workingTestRestoreFetch()")
                    page.wait_for_function("!gecoWorking.busy")
                finally:
                    controller._clock = original_clock
                # Depart during cancellable computation, then check the server outcome.
                release.clear()
                checkpoint_gate.clear()
                computation_started.clear()
                page.locator("#working-test-mode").get_by_text("both", exact=True).click()
                page.locator("#working-test-run").click()
                assert computation_started.wait(10)
                playwright.expect(abort).to_be_visible()
                departed_id = ids[-1]
                page.goto("about:blank")
                deadline = monotonic() + 5
                while app._geco_working.status(departed_id, heartbeat=False)["state"] == "running":
                    assert monotonic() < deadline
                    threading.Event().wait(0.02)
                checkpoint_gate.set()
                deadline = monotonic() + 5
                while app._geco_working.status(departed_id, heartbeat=False)["state"] != "canceled":
                    assert monotonic() < deadline
                    threading.Event().wait(0.02)
                assert departed_id not in published
            finally:
                commit_gate.set()
                checkpoint_gate.set()
                release.set()
                page.unroute_all(behavior="ignoreErrors")
                browser.close()
