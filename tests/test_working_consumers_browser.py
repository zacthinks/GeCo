"""Real Explore and Apply consumers: Abort before publication, then retry."""
from __future__ import annotations

import json
import threading

import pytest

from test_working_consumers import project_fixture, trained_fixture


def test_existing_operations_browser(tmp_path, monkeypatch):
    playwright = pytest.importorskip("playwright.sync_api")
    from dash import Input, Output, html
    from geometric_coder import project as project_module
    from geometric_coder.ui.app import create_app
    from geometric_coder.ui.server import GeCoServer

    project, gid = project_fixture(tmp_path)
    code, spec, _fit = trained_fixture(project)
    prior_view = project.create_view(geometry_id=gid, name="retained", method="pca")
    prior_draft = project.create_apply_run(code_id=code, source_kind="classifier", source_id=spec)
    before_views = project.views(gid)
    before_runs = project.apply_runs(code_id=code)
    before_proposals = project.apply_proposals(prior_draft)
    before_evidence = project.current_annotations(code)
    before_files = {p.name: p.read_bytes() for p in project.artifacts.view_dir.iterdir() if p.is_file()}
    entered, release = threading.Event(), threading.Event()

    def hold(fn):
        def wrapped(*args, **kwargs):
            result = fn(*args, **kwargs)
            if not release.is_set():
                entered.set()
                assert release.wait(20), "consumer gate timed out"
            return result
        return wrapped

    monkeypatch.setattr(project_module, "fit_view", hold(project_module.fit_view))
    monkeypatch.setattr(project, "transform_query", hold(project.transform_query))
    monkeypatch.setattr(project_module, "build_apply_proposals", hold(project_module.build_apply_proposals))
    app = create_app(project, device="cpu")
    # Observe actual candidate and committed stores without renderer internals.
    app.layout.children[0].children.append(html.Pre(id="cosine-test-probe", style={"display": "none"}))
    app.clientside_callback(
        """function(candidate, scores) { return JSON.stringify({candidate, scores}); }""",
        Output("cosine-test-probe", "children"),
        Input("semantic-result-candidate", "data"), Input("semantic-scores-store", "data"),
    )
    with GeCoServer(app, host="127.0.0.1", port=0).start() as server:
        with playwright.sync_playwright() as runner:
            browser = runner.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 1000})
            page.set_default_timeout(15000)
            overlay = page.locator(".geco-working-overlay")
            stage = page.locator(".geco-working-stage")
            abort = page.locator(".geco-working-abort")

            def cancel(stage_text):
                assert entered.wait(10)
                playwright.expect(stage).to_contain_text(stage_text)
                playwright.expect(abort).to_be_visible()
                abort.click()
                playwright.expect(stage).to_contain_text("Stopping")
                release.set()

            def idle():
                overlay.wait_for(state="hidden")
                page.wait_for_function("!gecoWorking.busy")

            def reset():
                entered.clear()
                release.clear()

            try:
                page.goto(server.url)
                page.locator("#projection-open-button").wait_for(state="visible")
                idle()
                page.locator("#projection-open-button").click()
                page.locator("#projection-modal").wait_for(state="visible")
                page.locator("#projection-name").fill("new view")
                page.evaluate("dash_clientside.set_props('projection-method', {value: 'pca'})")
                page.locator("#projection-create-button").click()
                cancel("Fitting view")
                playwright.expect(page.locator("#projection-create-status")).to_contain_text("canceled")
                idle()
                assert project.views(gid) == before_views
                assert {p.name: p.read_bytes() for p in project.artifacts.view_dir.iterdir()
                        if p.is_file()} == before_files
                page.locator("#projection-create-button").click()
                page.locator("#projection-modal").wait_for(state="hidden")
                idle()
                assert len(project.views(gid)) == len(before_views) + 1
                assert project.database.get_view(prior_view)["name"] == "retained"

                reset()
                page.locator("#semantic-query").fill("clear")
                page.locator("#semantic-search-button").click()
                cancel("Transforming query")
                playwright.expect(page.locator("#semantic-search-status")).to_contain_text("canceled")
                idle()
                assert project.saved_semantic_searches.find("clear", gid) is None
                page.locator("#semantic-search-button").click()
                page.wait_for_function(
                    "() => document.querySelector('#semantic-search-status')?.innerText.trim() === ''"
                )
                idle()
                assert project.saved_semantic_searches.find("clear", gid) is not None

                # Gate the first real registration response at fetch, then
                # supersede the pending ticket before Dash dispatches it.
                cache = project.saved_semantic_searches
                cache.register("excellent")
                cache.register("weak")
                page.evaluate("""() => {
                    window.cosineRegistrationIds = [];
                    window.cosineOriginalFetch = window.fetch;
                    window.fetch = async (...args) => {
                        const response = await window.cosineOriginalFetch(...args);
                        const url = String(args[0]);
                        if (url.includes('/_geco/working/') && url.endsWith('/register')) {
                            window.cosineRegistrationIds.push(url.split('/').at(-2));
                            if (window.cosineRegistrationIds.length === 1)
                                await new Promise(resolve => { window.releaseCosineRegistration = resolve; });
                        }
                        return response;
                    };
                }""")

                def select(query):
                    page.evaluate("(query) => dash_clientside.set_props('semantic-active-query', {data: query})", query)

                def resolved(query, previous_token=None):
                    page.wait_for_function("""([query, previousToken]) => {
                        const probe = JSON.parse(document.querySelector('#cosine-test-probe').textContent || '{}');
                        return probe.scores?.query === query && probe.scores?.token &&
                            probe.scores.token !== previousToken &&
                            probe.candidate?.token === probe.scores.token;
                    }""", arg=[query, previous_token])
                    return json.loads(page.locator("#cosine-test-probe").text_content())

                select("excellent")
                page.wait_for_function("typeof window.releaseCosineRegistration === 'function'")
                old_generation = page.evaluate("window.gecoCosineRequestGeneration")
                select("weak")
                page.wait_for_function("(old) => window.gecoCosineRequestGeneration > old", arg=old_generation)
                assert len(page.evaluate("window.cosineRegistrationIds")) == 1
                page.evaluate("window.releaseCosineRegistration()")
                first = resolved("weak")
                idle()
                ids = page.evaluate("window.cosineRegistrationIds")
                assert len(ids) == 2
                assert app._geco_working.status(ids[0])["state"] == "rejected"
                assert app._geco_working.status(ids[1])["state"] == "succeeded"
                assert cache.find("excellent", gid) is None
                assert cache.find("weak", gid) is not None
                page.evaluate("window.fetch = window.cosineOriginalFetch")

                # Cache-first reuse and a genuine stale candidate for the same
                # query and geometry after an intervening different selection.
                original_transform = project.transform_query

                def forbidden(*args, **kwargs):
                    raise AssertionError("Cached cosine scores must not be recomputed")

                monkeypatch.setattr(project, "transform_query", forbidden)
                select("clear")
                resolved("clear")
                idle()
                select("weak")
                latest = resolved("weak", first["scores"]["token"])
                idle()
                assert latest["candidate"]["request_generation"] > first["candidate"]["request_generation"]
                page.evaluate("(candidate) => dash_clientside.set_props('semantic-result-candidate', {data: candidate})",
                              first["candidate"])
                page.wait_for_function("""(token) => {
                    const probe = JSON.parse(document.querySelector('#cosine-test-probe').textContent || '{}');
                    return probe.candidate?.token === token;
                }""", arg=first["candidate"]["token"])
                page.evaluate("() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
                assert json.loads(page.locator("#cosine-test-probe").text_content())["scores"] == latest["scores"]
                idle()
                monkeypatch.setattr(project, "transform_query", original_transform)

                # The superseded uncached search remains retryable. A later
                # selection during an admitted transform waits for only that
                # correlated task to finish before acquiring its own ticket.
                reset()
                select("excellent")
                assert entered.wait(10)
                running_id = page.evaluate("window.gecoCosineTicket")
                assert app._geco_working.status(running_id)["state"] == "running"
                cache.register("terrible")
                old_generation = page.evaluate("window.gecoCosineRequestGeneration")
                select("terrible")
                page.wait_for_function("(old) => window.gecoCosineRequestGeneration > old", arg=old_generation)
                release.set()
                resolved("terrible")
                idle()
                assert app._geco_working.status(running_id)["state"] == "succeeded"
                assert cache.find("excellent", gid) is not None
                assert cache.find("terrible", gid) is not None

                reset()
                page.get_by_text("Apply and Review", exact=True).first.click()
                page.locator("#apply-generate").wait_for(state="visible")
                page.wait_for_function(
                    "() => document.querySelector('#apply-source-dropdown')?.innerText.includes('Classifier:')"
                )
                idle()
                page.locator("#apply-generate").click()
                cancel("Building reviewable proposals")
                playwright.expect(page.locator("#apply-status")).to_contain_text("canceled")
                idle()
                assert project.apply_runs(code_id=code) == before_runs
                assert project.apply_proposals(prior_draft) == before_proposals
                assert project.current_annotations(code) == before_evidence
                page.locator("#apply-generate").click()
                playwright.expect(page.locator("#apply-status")).to_contain_text("Created draft")
                idle()
                assert len(project.apply_runs(code_id=code)) == len(before_runs) + 1
                assert project.apply_proposals(prior_draft) == before_proposals
                assert project.current_annotations(code) == before_evidence
            finally:
                release.set()
                page.evaluate("window.releaseCosineRegistration?.()")
                browser.close()
