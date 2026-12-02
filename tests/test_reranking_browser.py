"""Real Explore rerank Run/Abort/Run and cache-only Load through Chromium."""
from __future__ import annotations

import threading

import numpy as np
import pandas as pd
import pytest


def test_reranking_browser(tmp_path, monkeypatch):
    playwright = pytest.importorskip("playwright.sync_api")
    from geometric_coder import CountGeometry, GeometricCoder, reranking
    from geometric_coder.explore import deterministic_page
    from geometric_coder.ui.app import create_app
    from geometric_coder.ui.server import GeCoServer

    project = GeometricCoder.create(
        project_dir=tmp_path / "rerank.geco",
        data=pd.DataFrame({"id": list(range(20)), "text": [f"word {i}" for i in range(20)]}),
        keys=["id"], text="text", metadata=[],
        geometries={
            "lexical": CountGeometry(lemmatize=False, weighting="tfidf"),
            "other": CountGeometry(lemmatize=False, weighting="count"),
        },
    )
    cache = project.saved_semantic_searches
    lexical_id = int(project.database.get_geometry_by_name("lexical")["geometry_id"])
    other_id = int(project.database.get_geometry_by_name("other")["geometry_id"])
    with project.database.connect() as con:
        con.execute("UPDATE geometries SET supports_query=0 WHERE geometry_id=?", (other_id,))
    model_id = reranking.RERANK_MODELS[0][0]
    cache.store_rerank(cache.capture_rerank("q", model_id), [0], [5.], provenance={})
    prior = cache.find_rerank("q", model_id)
    fail = threading.Event()
    gate = threading.Event()
    entered = threading.Event()
    calls = []

    class Scorer:
        def predict(self, pairs, **kwargs):
            calls.extend(pairs)
            if fail.is_set():
                raise RuntimeError("controlled scorer failure")
            if len(calls) > 8 and not gate.is_set():
                entered.set()
                assert gate.wait(20)
            return np.array([float(text.split()[-1]) - 10 for _, text in pairs])

    monkeypatch.setattr(reranking, "_load_model", lambda *args: (Scorer(), "a" * 40))
    app = create_app(project, device="cpu")
    with GeCoServer(app, host="127.0.0.1", port=0).start() as server:
        with playwright.sync_playwright() as runner:
            browser = runner.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 1000})
            page.set_default_timeout(15000)
            try:
                page.goto(server.url)
                page.locator("#semantic-query").wait_for(state="visible")
                page.locator("#semantic-load-open").click()
                page.get_by_text("Reranking · " + model_id, exact=False).wait_for()
                page.locator("#semantic-load-list").get_by_role("button", name="Load", exact=True).click()
                playwright.expect(page.locator("#semantic-search-status")).to_contain_text("1/20")
                assert calls == []
                page.locator("#semantic-rerank-option input").check()
                page.locator("#semantic-query").fill("q")
                page.locator("#semantic-query").press("Enter")
                page.locator("#rerank-modal").wait_for(state="visible")
                page.locator("#rerank-cancel").click()
                page.locator("#rerank-modal").wait_for(state="hidden")
                assert calls == []
                page.locator("#semantic-search-button").click()
                page.locator("#rerank-all input").check()
                page.locator("#rerank-run").click()
                assert entered.wait(15)
                bar = page.locator(".geco-working-progress")
                playwright.expect(bar).to_have_attribute("value", "8")
                abort = page.locator(".geco-working-abort")
                playwright.expect(abort).to_be_visible()
                abort.click()
                playwright.expect(page.locator(".geco-working-stage")).to_contain_text("Stopping")
                gate.set()
                playwright.expect(page.locator("#rerank-run-status")).to_contain_text("canceled")
                page.locator(".geco-working-overlay").wait_for(state="hidden")
                assert cache.find_rerank("q", model_id) == prior
                playwright.expect(page.locator("#semantic-search-status")).to_contain_text("1/20")
                page.wait_for_function("!gecoWorking.busy")
                page.locator("#rerank-run").click()
                page.locator("#rerank-modal").wait_for(state="hidden")
                playwright.expect(page.locator("#semantic-search-status")).to_contain_text("20/20")
                saved = cache.find_rerank("q", model_id)
                assert saved["result_id"] != prior["result_id"]
                assert saved["scores"] == [float(i) - 10 for i in range(20)]
                playwright.expect(page.locator("#nav-most-similar")).to_have_text("Most relevant")
                page.wait_for_function("!gecoWorking.busy")
                # Seed another model's partial result and a cosine result for
                # the identical query. Load must not calculate either.
                partial_model = reranking.RERANK_MODELS[1][0]
                partial_id = cache.store_rerank(cache.capture_rerank("q", partial_model),
                                                [0, 2, 4], [-5., 0., 5.], provenance={})
                cache.store("q", lexical_id, np.linspace(0., 1., 20))
                calls_before = len(calls)
                page.locator("#semantic-load-open").click()
                rows = page.locator("#semantic-load-list .saved-filter-set-row")
                playwright.expect(rows).to_have_count(3)
                # Corrupt just the prospective saved entry. A failed Load
                # must retain the previous active full result and report why.
                with project.database.connect() as con:
                    coverage = con.execute(
                        "SELECT coverage_blob FROM semantic_search_results WHERE result_id=?",
                        (partial_id,),
                    ).fetchone()[0]
                    con.execute("UPDATE semantic_search_results SET coverage_blob=? WHERE result_id=?",
                                (b"invalid coverage", partial_id))
                rows.filter(has_text=partial_model).get_by_role("button", name="Load", exact=True).click()
                playwright.expect(page.locator("#semantic-load-status")).to_contain_text("Cannot load reranking")
                playwright.expect(page.locator("#semantic-search-status")).to_contain_text("20/20")
                assert len(calls) == calls_before
                with project.database.connect() as con:
                    con.execute("UPDATE semantic_search_results SET coverage_blob=? WHERE result_id=?",
                                (coverage, partial_id))
                rows.filter(has_text=partial_model).get_by_role("button", name="Load", exact=True).click()
                playwright.expect(page.locator("#semantic-search-status")).to_contain_text("3/20")
                playwright.expect(page.locator("#semantic-search-status")).to_contain_text(partial_model)
                assert len(calls) == calls_before

                def map_ready(eligible, unscored):
                    page.wait_for_function(
                        """counts => {
                            const d = document.querySelector('#geometry-map .js-plotly-plot')?.data;
                            return d?.[1]?.customdata?.length === counts[0] &&
                                   d?.[4]?.name === 'Unscored' &&
                                   d[4].customdata?.length === counts[1];
                        }""", arg=[eligible, unscored],
                    )

                map_ready(3, 17)
                page.evaluate("dash_clientside.set_props('semantic-range-slider', {value: [-1, 1]})")
                map_ready(1, 17)
                page.evaluate("(id) => dash_clientside.set_props('geometry-dropdown', {value: id})", other_id)
                page.wait_for_function(
                    """() => document.querySelector('#geometry-dropdown')?.innerText.includes('other')"""
                )
                map_ready(1, 17)
                assert len(calls) == calls_before
                # A real navigation callback receives the Plotly click payload
                # for an unscored point; patch must retain both outlines.
                unscored_id = page.evaluate(
                    "() => document.querySelector('#geometry-map .js-plotly-plot').data[4].customdata[0]"
                )
                page.evaluate(
                    "(id) => dash_clientside.set_props('geometry-map', {clickData: {points: [{customdata: id}]}})",
                    unscored_id,
                )
                page.wait_for_function(
                    """id => {
                        const d = document.querySelector('#geometry-map .js-plotly-plot')?.data;
                        return d?.[2]?.customdata?.includes(id) && d?.[3]?.customdata?.includes(id);
                    }""", arg=unscored_id,
                )
                page.locator("#navigation-new-only input").uncheck()
                page.locator("#nav-most-similar").click()
                scored_id = int(project.database.unit_rows_at_positions([2])[0]["unit_id"])
                page.wait_for_function(
                    """id => document.querySelector('#geometry-map .js-plotly-plot')?.data?.[3]?.customdata?.includes(id)""",
                    arg=scored_id,
                )
                page.locator("#navigation-new-only input").check()
                page.locator("#nav-least-similar").click()
                playwright.expect(page.locator("#navigation-status")).to_contain_text("No new scored unit")
                # Page changes must retain the active model and exclude unscored
                # observations from relevance navigation.
                page.locator("#page-size").fill("5")
                page.locator("#page-size").press("Tab")
                # Page membership is a stable shuffled partition, not
                # contiguous positions. Check exact point identities as well
                # as counts on each page, until reaching an entirely unscored page.
                scored_positions = {0, 2, 4}
                for index in range(4):
                    if index:
                        page.locator("#page-next").click()
                    positions = set(deterministic_page(
                        20, page_size=5, page_index=index, seed=0,
                    ).positions.tolist())
                    expected_unscored = sorted(
                        int(row["unit_id"]) for row in project.database.unit_rows_at_positions(
                            sorted(positions - scored_positions)
                        )
                    )
                    page.wait_for_function(
                        """ids => {
                            const d = document.querySelector('#geometry-map .js-plotly-plot')?.data;
                            return d?.[4]?.name === 'Unscored' &&
                                JSON.stringify([...d[4].customdata].sort((a,b) => a-b)) === JSON.stringify(ids);
                        }""", arg=expected_unscored,
                    )
                    map_ready(int(2 in positions), len(expected_unscored))
                    if not positions.intersection(scored_positions):
                        break
                else:
                    pytest.fail("Expected at least one entirely unscored page.")
                page.locator("#nav-most-similar").click()
                playwright.expect(page.locator("#navigation-status")).to_contain_text("No new scored unit")
                assert len(calls) == calls_before
                # Literal filtering also excludes otherwise eligible unscored points.
                page.locator("#literal-query").fill("no matching passage")
                page.locator("#literal-query").press("Tab")
                map_ready(0, 0)
                page.locator("#literal-query").fill("")
                page.locator("#literal-query").press("Tab")
                map_ready(0, 5)
                # Failure keeps prior result and active model. Modal cancellation
                # also preserves the existing range and map.
                page.locator("#semantic-search-button").click()
                fail.set()
                page.locator("#rerank-run").click()
                playwright.expect(page.locator("#rerank-run-status")).to_contain_text("controlled scorer failure")
                page.locator(".geco-working-overlay").wait_for(state="hidden")
                page.wait_for_function("!gecoWorking.busy")
                assert cache.find_rerank("q", model_id)["result_id"] == saved["result_id"]
                playwright.expect(page.locator("#semantic-search-status")).to_contain_text(partial_model)
                page.locator("#rerank-cancel").click()
                page.locator("#rerank-modal").wait_for(state="hidden")
                fail.clear()
                # Explicit clearing does not delete saved searches. A cosine
                # Load on the queryable geometry must still be cache-first.
                page.locator("#nav-clear-colors").click()
                playwright.expect(page.locator("#semantic-search-status")).to_have_text("")
                page.wait_for_function(
                    """() => document.querySelector('#geometry-map .js-plotly-plot')?.data?.length === 4"""
                )
                page.evaluate("(id) => dash_clientside.set_props('geometry-dropdown', {value: id})", lexical_id)
                page.wait_for_function(
                    """() => document.querySelector('#geometry-dropdown')?.innerText.includes('lexical')"""
                )
                page.locator("#semantic-load-open").click()
                rows.filter(has_text="Cosine similarity").get_by_role("button", name="Load", exact=True).click()
                playwright.expect(page.locator("#nav-most-similar")).to_have_text("Most similar")
                playwright.expect(page.locator("#semantic-range-wrap")).to_be_visible()
                assert cache.find("q", lexical_id)["scores"] == np.linspace(0., 1., 20).tolist()
                # Scoped deletion of the cosine entry leaves both rerank results.
                page.locator("#semantic-load-open").click()
                page.once("dialog", lambda dialog: dialog.accept())
                rows.filter(has_text="Cosine similarity").get_by_role("button", name="Delete", exact=True).click()
                playwright.expect(rows).to_have_count(2)
                assert cache.query_id("q") is None
                assert cache.find_rerank("q", model_id) is not None
                assert cache.find_rerank("q", partial_model) is not None
                page.once("dialog", lambda dialog: dialog.accept())
                rows.filter(has_text=partial_model).get_by_role("button", name="Delete", exact=True).click()
                playwright.expect(rows).to_have_count(1)
                assert cache.find_rerank("q", partial_model) is None
                assert cache.find_rerank("q", model_id) is not None
                # Browser reload resets active search but Load restores the
                # durable result with no model execution.
                calls_before = len(calls)
                page.reload()
                page.locator("#semantic-query").wait_for(state="visible")
                page.locator("#semantic-load-open").click()
                rows.get_by_role("button", name="Load", exact=True).click()
                playwright.expect(page.locator("#semantic-search-status")).to_contain_text("20/20")
                assert len(calls) == calls_before
                # Explicit sampled Run evaluates exactly the requested number
                # of fresh pairs from the atomic corpus (not just the current page).
                page.wait_for_function("!gecoWorking.busy")
                page.locator("#semantic-rerank-option input").check()
                page.locator("#semantic-search-button").click()
                page.locator("#rerank-all input").uncheck()
                page.locator("#rerank-sample-size").fill("3")
                page.locator("#rerank-run").click()
                page.locator("#rerank-modal").wait_for(state="hidden")
                playwright.expect(page.locator("#semantic-search-status")).to_contain_text("3/20")
                sampled = cache.find_rerank("q", model_id)
                assert sampled["result_id"] != saved["result_id"]
                assert len(sampled["positions"]) == 3
                assert sampled["scores"] == [float(i) - 10 for i in sampled["positions"]]
                assert len(calls) == calls_before + 3

                # Native close-but-distinct scores must survive the actual
                # default slider callback, map coloring and relevance navigation.
                # Load a durable fixture; do not run another model evaluation.
                native = [2.0, 2.0 + 4e-6, 2.0 + 8e-6]
                cache.store_rerank(cache.capture_rerank("native-narrow", partial_model),
                                   [0, 2, 4], native, provenance={})
                calls_before = len(calls)
                page.wait_for_function("!gecoWorking.busy")
                page.locator("#page-size").fill("20")
                page.locator("#page-size").press("Tab")
                page.locator("#semantic-load-open").click()
                rows.filter(has_text="native-narrow").get_by_role("button", name="Load", exact=True).click()
                playwright.expect(page.locator("#semantic-search-status")).to_contain_text(partial_model)
                map_ready(3, 17)
                page.wait_for_function(
                    """bounds => {
                        const m = document.querySelector('#geometry-map .js-plotly-plot')?.data?.[1]?.marker;
                        return m?.cmin === bounds[0] && m?.cmax === bounds[1];
                    }""", arg=[native[0], native[-1]],
                )
                unscored_id = int(project.database.unit_rows_at_positions([1])[0]["unit_id"])
                maximum_id = int(project.database.unit_rows_at_positions([4])[0]["unit_id"])
                page.evaluate(
                    "(id) => dash_clientside.set_props('geometry-map', {clickData: {points: [{customdata: id}]}})",
                    unscored_id,
                )
                page.wait_for_function(
                    """id => document.querySelector('#geometry-map .js-plotly-plot')?.data?.[3]?.customdata?.includes(id)""",
                    arg=unscored_id,
                )
                page.locator("#navigation-new-only input").uncheck()
                page.locator("#nav-most-similar").click()
                page.wait_for_function(
                    """id => document.querySelector('#geometry-map .js-plotly-plot')?.data?.[3]?.customdata?.includes(id)""",
                    arg=maximum_id,
                )
                page.evaluate(
                    "(value) => dash_clientside.set_props('semantic-range-slider', {value})",
                    [native[1], native[-1]],
                )
                map_ready(2, 17)
                page.wait_for_function(
                    """bounds => {
                        const m = document.querySelector('#geometry-map .js-plotly-plot')?.data?.[1]?.marker;
                        return m?.cmin === bounds[0] && m?.cmax === bounds[1];
                    }""", arg=[native[0], native[-1]],
                )
                page.evaluate("(id) => dash_clientside.set_props('geometry-dropdown', {value: id})", other_id)
                page.wait_for_function(
                    """() => document.querySelector('#geometry-dropdown')?.innerText.includes('other')"""
                )
                map_ready(2, 17)
                assert len(calls) == calls_before
            finally:
                gate.set()
                browser.close()
