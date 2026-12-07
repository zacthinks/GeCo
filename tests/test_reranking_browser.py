"""Real Explore rerank Run/Abort/Run and cache-only Load through Chromium."""
from __future__ import annotations

import json
import threading

import numpy as np
import pandas as pd
import pytest


def _saved_row(page, signed_id):
    """Identify a row by the agreed stable action ID, not its display label."""
    button_id = json.dumps(
        {"index": signed_id, "type": "semantic-load-query"},
        sort_keys=True, separators=(",", ":"),
    )
    return page.locator("#semantic-load-list .saved-filter-set-row").filter(
        has=page.locator(f"button[id='{button_id}']")
    )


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
                _saved_row(page, -prior["result_id"]).wait_for()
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
                _saved_row(page, -partial_id).get_by_role("button", name="Load", exact=True).click()
                playwright.expect(page.locator("#semantic-load-status")).to_contain_text("Cannot load reranking")
                playwright.expect(page.locator("#semantic-search-status")).to_contain_text("20/20")
                assert len(calls) == calls_before
                with project.database.connect() as con:
                    con.execute("UPDATE semantic_search_results SET coverage_blob=? WHERE result_id=?",
                                (coverage, partial_id))
                _saved_row(page, -partial_id).get_by_role("button", name="Load", exact=True).click()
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
                _saved_row(page, -partial_id).get_by_role("button", name="Delete", exact=True).click()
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



def test_saved_semantic_load_dialog_browser(tmp_path, monkeypatch):
    """Unified catalog controls operate on saved identities, not science state."""
    playwright = pytest.importorskip("playwright.sync_api")
    from geometric_coder import CountGeometry, GeometricCoder, reranking
    from geometric_coder.ui.app import create_app
    from geometric_coder.ui.server import GeCoServer

    project = GeometricCoder.create(
        project_dir=tmp_path / "saved-search-dialog.geco",
        data=pd.DataFrame({"id": list(range(20)), "text": [f"word {i}" for i in range(20)]}),
        keys=["id"], text="text", metadata=[],
        geometries={"lexical": CountGeometry(lemmatize=False, weighting="tfidf")},
    )
    cache = project.saved_semantic_searches
    gid = int(project.database.get_geometry_by_name("lexical")["geometry_id"])
    model = reranking.RERANK_MODELS[0][0]
    custom_model = "research-lab/" + "custom-reranker-" + "m" * 45
    other_model = reranking.RERANK_MODELS[1][0]
    shared = "alpha [x]"
    long_query = "Middle " + "unbroken" * 40
    calls = []

    def unexpected_inference(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("Saved catalog interaction must not run inference")

    monkeypatch.setattr(reranking, "_load_model", unexpected_inference)
    monkeypatch.setattr(project, "semantic_search", unexpected_inference)
    app = create_app(project, device="cpu")

    def rerank(query, model_id, positions, scores):
        return cache.store_rerank(
            cache.capture_rerank(query, model_id), positions, scores, provenance={},
        )

    with GeCoServer(app, host="127.0.0.1", port=0).start() as server:
        with playwright.sync_playwright() as runner:
            browser = runner.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 1000})
            page.set_default_timeout(15000)
            try:
                page.goto(server.url)
                page.locator("#semantic-query").wait_for(state="visible")
                modal = page.locator("#semantic-load-modal")
                listing = page.locator("#semantic-load-list")
                rows = listing.locator(".saved-filter-set-row")
                loads = listing.get_by_role("button", name="Load", exact=True)
                status = page.locator("#semantic-search-status")

                def open_dialog():
                    page.locator("#semantic-load-open").click()
                    playwright.expect(modal).to_be_visible()

                def close_dialog():
                    page.locator("#semantic-load-close").click()
                    playwright.expect(modal).to_be_hidden()

                def set_control(control, value):
                    # Match existing browser fixtures: Dash's public set_props
                    # exercises real callbacks without depending on dropdown
                    # widget internals or keyboard behavior.
                    page.evaluate(
                        "([id, value]) => dash_clientside.set_props(id, {value})",
                        [control, value],
                    )

                def order(*groups):
                    # A group of multiple IDs is a genuine sort tie. Require
                    # the correct global group order and membership, without
                    # inventing an unspecified tie-break direction.
                    page.wait_for_function(
                        """groups => {
                            const ids = [...document.querySelectorAll(
                                '#semantic-load-list button'
                            )].filter(b => b.textContent.trim() === 'Load')
                              .map(b => JSON.parse(b.id).index);
                            if (ids.length !== groups.flat().length) return false;
                            let offset = 0;
                            return groups.every(group => {
                                const actual = ids.slice(offset, offset + group.length);
                                offset += group.length;
                                return new Set(actual).size === group.length &&
                                    actual.every(id => group.includes(id));
                            });
                        }""", arg=[list(group) for group in groups],
                    )
                    playwright.expect(loads).to_have_count(sum(map(len, groups)))
                    return loads.evaluate_all(
                        "buttons => buttons.map(b => JSON.parse(b.id).index)"
                    )

                def filter_query(value):
                    page.locator("#semantic-load-search").fill(value)
                    page.locator("#semantic-load-search").press("Tab")

                def confirm_delete(signed_id, accept):
                    # Both dismissal and acceptance must reach the real
                    # browser confirmation dialog, not a mocked callback.
                    page.once("dialog", lambda dialog: (
                        dialog.accept() if accept else dialog.dismiss()
                    ))
                    with page.expect_event("dialog"):
                        _saved_row(page, signed_id).get_by_role(
                            "button", name="Delete", exact=True,
                        ).click()

                open_dialog()
                playwright.expect(listing).to_contain_text("No saved semantic searches")
                playwright.expect(rows).to_have_count(0)
                empty_message = listing.inner_text()
                close_dialog()

                # Fix actual persisted dates; do not depend on clock ticks or
                # insertion order. Cosine dates belong to query creation,
                # not its (deliberately different) cached result timestamp.
                shared_cosine = cache.store(shared, gid, np.linspace(0., 1., 20))
                main_rid = rerank(shared, model, [0, 2, 4], [-2., 0., 2.])
                custom_rid = rerank(shared, custom_model, [1, 3], [7., 8.])
                zulu = cache.store("Zulu", gid, np.linspace(1., 0., 20))
                beta = rerank("Beta [x]", other_model, [5], [1.])
                middle = rerank(long_query, other_model, [6], [1.])

                def stamp(day):
                    return f"2026-01-{day:02d}T12:34:56.000Z"

                with project.database.connect() as con:
                    for qid, day in [(shared_cosine, 2), (zulu, 6)]:
                        con.execute(
                            "UPDATE semantic_queries SET created_at=? WHERE query_id=?",
                            (stamp(day), qid),
                        )
                    con.execute(
                        "UPDATE semantic_search_results SET created_at=? WHERE query_id=? AND method='cosine'",
                        (stamp(9), shared_cosine),
                    )
                    for rid, day in [(main_rid, 5), (custom_rid, 5), (beta, 1), (middle, 3)]:
                        con.execute(
                            "UPDATE semantic_search_results SET created_at=? WHERE result_id=?",
                            (stamp(day), rid),
                        )

                initial_catalog = (cache.queries(), cache.rerank_results())
                twins = (-main_rid, -custom_rid)
                all_shared = (shared_cosine, *twins)
                newest = ((zulu,), twins, (-middle,), (shared_cosine,), (-beta,))
                oldest = ((-beta,), (shared_cosine,), (-middle,), twins, (zulu,))
                az = (all_shared, (-beta,), (-middle,), (zulu,))
                za = ((zulu,), (-middle,), (-beta,), all_shared)

                open_dialog()
                first_order = order(*newest)
                table = listing.get_by_role("table", name="Saved semantic searches")
                playwright.expect(table.get_by_role("columnheader")).to_have_text(
                    ["Query", "Search method", "Created (UTC)", "Actions"]
                )
                playwright.expect(table.locator("tbody > tr")).to_have_count(6)
                assert table.locator("thead th").first.evaluate(
                    "e => getComputedStyle(e).position"
                ) == "sticky"
                for signed_id, method in [
                    (shared_cosine, "Cosine similarity"), (zulu, "Cosine similarity"),
                    (-main_rid, "Reranking"), (-custom_rid, "Reranking"),
                    (-beta, "Reranking"), (-middle, "Reranking"),
                ]:
                    row = _saved_row(page, signed_id)
                    badge = row.locator(".semantic-load-method-badge")
                    playwright.expect(badge).to_have_text(method)
                    playwright.expect(badge).to_have_class(
                        "semantic-load-method-badge " + ("rerank" if signed_id < 0 else "cosine")
                    )
                    playwright.expect(row.locator("td")).to_have_count(4)
                    playwright.expect(row.locator("td:nth-child(2)")).to_have_text(method)
                    playwright.expect(row).to_contain_text("2026")
                    assert "T12:34:56" not in row.inner_text()
                    # Load and Delete must carry the same signed identity.
                    delete = row.get_by_role("button", name="Delete", exact=True)
                    assert json.loads(delete.get_attribute("id")) == {
                        "index": signed_id, "type": "semantic-delete-query",
                    }
                for rid, identifier, count in [
                    (main_rid, model, "3/20"), (custom_rid, custom_model, "2/20"),
                ]:
                    row = _saved_row(page, -rid)
                    assert count in row.inner_text().replace(" ", "")
                    # Full model ID may live in visible text, title, or an
                    # accessibility label; don't lock in presentation markup.
                    accessible = row.evaluate(
                        """row => [row.textContent, ...[row, ...row.querySelectorAll('*')]
                            .flatMap(e => [e.getAttribute('title'), e.getAttribute('aria-label')])]
                            .filter(Boolean).join('\\n')"""
                    )
                    assert identifier in accessible
                long_row = _saved_row(page, -middle)
                title = long_row.locator(".semantic-load-query-title")
                details = long_row.locator("details")
                playwright.expect(title).to_have_text(long_query)
                playwright.expect(title).to_have_attribute("title", long_query)
                short_details = _saved_row(page, zulu).locator("details")
                playwright.expect(short_details).to_have_attribute("data-query-fits", "true")
                playwright.expect(short_details.get_by_text("Show full query")).to_be_hidden()
                playwright.expect(details).to_have_attribute("data-query-fits", "false")
                assert not details.evaluate("e => e.open")
                clipped_height = title.evaluate("e => e.clientHeight")
                assert title.evaluate("e => e.scrollHeight > e.clientHeight + 1")
                details.get_by_text("Show full query").click()
                playwright.expect(details.get_by_text("Show less")).to_be_visible()
                assert details.evaluate("e => e.open")
                assert title.evaluate("e => e.clientHeight") > clipped_height
                assert title.evaluate("e => e.scrollHeight <= e.clientHeight + 1")
                assert listing.evaluate("e => e.scrollWidth <= e.clientWidth + 2")
                details.get_by_text("Show less").click()
                playwright.expect(details.get_by_text("Show full query")).to_be_visible()
                assert not details.evaluate("e => e.open")
                assert title.evaluate("e => e.clientHeight") == clipped_height
                assert order(*newest) == first_order
                assert (cache.queries(), cache.rerank_results()) == initial_catalog
                playwright.expect(modal).to_be_visible()
                playwright.expect(status).to_have_text("")
                assert calls == []
                assert listing.evaluate("e => e.scrollWidth <= e.clientWidth + 2")

                set_control("semantic-load-sort", "oldest")
                order(*oldest)
                set_control("semantic-load-sort", "az")
                az_first = order(*az)
                set_control("semantic-load-sort", "za")
                order(*za)
                set_control("semantic-load-sort", "az")
                assert order(*az) == az_first
                set_control("semantic-load-sort", "newest")
                assert order(*newest) == first_order

                # Case-insensitive, trimmed, literal filtering, across both
                # methods. Brackets are intentionally a regex metacharacter.
                filter_query("  [X]  ")
                order(twins, (shared_cosine,), (-beta,))
                filter_query("  ALPHA [X] ")
                order(twins, (shared_cosine,))
                set_control("semantic-load-method", "cosine")
                order((shared_cosine,))
                set_control("semantic-load-method", "rerank")
                order(twins)
                set_control("semantic-load-method", "all")
                order(twins, (shared_cosine,))
                filter_query("cross-encoder")
                order()
                assert listing.inner_text().strip()
                assert listing.inner_text() != empty_message
                playwright.expect(listing).to_contain_text("match", ignore_case=True)
                filter_query("")
                order(*newest)
                assert (cache.queries(), cache.rerank_results()) == initial_catalog
                playwright.expect(status).to_have_text("")
                assert calls == []

                # Load the custom duplicate first, proving that identity is
                # not collapsed to the curated model with the same query.
                _saved_row(page, -custom_rid).get_by_role("button", name="Load", exact=True).click()
                playwright.expect(modal).to_be_hidden()
                playwright.expect(status).to_contain_text(custom_model)
                playwright.expect(status).to_contain_text("2/20")
                open_dialog()
                filter_query("")
                set_control("semantic-load-method", "all")
                set_control("semantic-load-sort", "newest")
                order(*newest)

                # Select a particular duplicate query/model through its signed
                # row; subsequent filter/sort/refresh must preserve this map.
                _saved_row(page, -main_rid).get_by_role("button", name="Load", exact=True).click()
                playwright.expect(modal).to_be_hidden()
                playwright.expect(status).to_contain_text(model)
                playwright.expect(status).to_contain_text("3/20")
                playwright.expect(page.locator("#semantic-query")).to_have_value(shared)
                playwright.expect(page.locator("#nav-most-similar")).to_have_text("Most relevant")

                def map_ready(count):
                    page.wait_for_function(
                        """count => {
                            const d = document.querySelector('#geometry-map .js-plotly-plot')?.data;
                            return d?.[1]?.customdata?.length === count &&
                                d?.[4]?.name === 'Unscored' && d[4].customdata.length === 17;
                        }""", arg=count,
                    )

                map_ready(3)
                set_control("semantic-range-slider", [-1, 1])
                map_ready(1)
                def active_preserved():
                    playwright.expect(status).to_contain_text(model)
                    playwright.expect(status).to_contain_text("3/20")
                    playwright.expect(page.locator("#semantic-query")).to_have_value(shared)
                    map_ready(1)
                    assert calls == []

                open_dialog()
                filter_query("[x]")
                set_control("semantic-load-method", "rerank")
                set_control("semantic-load-sort", "oldest")
                order((-beta,), twins)
                active_preserved()
                confirm_delete(-custom_rid, accept=False)
                order((-beta,), twins)
                assert cache.find_rerank(shared, custom_model)["result_id"] == custom_rid
                active_preserved()
                confirm_delete(-custom_rid, accept=True)
                # Refresh should keep query/method/sort; otherwise other rows
                # would reappear, including the same-query cosine entry.
                order((-beta,), (-main_rid,))
                playwright.expect(page.locator("#semantic-load-search")).to_have_value("[x]")
                playwright.expect(modal).to_be_visible()
                assert cache.find_rerank(shared, custom_model) is None
                assert cache.find_rerank(shared, model)["result_id"] == main_rid
                assert cache.find(shared, gid) is not None
                active_preserved()

                # A row removed after rendering must not load a replacement or
                # silently clear the current search.
                filter_query("Beta")
                order((-beta,))
                cache.delete_rerank(beta)
                _saved_row(page, -beta).get_by_role("button", name="Load", exact=True).click()
                playwright.expect(page.locator("#semantic-load-status")).to_contain_text(
                    "no longer available", ignore_case=True,
                )
                playwright.expect(modal).to_be_visible()
                active_preserved()
                close_dialog()

                # Force the public refresh store after close, as a late
                # delete/refresh callback could do. Wait for its server
                # response rather than sleeping; it must not reopen the modal.
                with page.expect_response(
                    lambda response: "/_dash-update-component" in response.url
                    and "semantic-load-refresh.data" in (
                        response.request.post_data_json or {}
                    ).get("changedPropIds", [])
                ) as refresh_response:
                    page.evaluate(
                        "dash_clientside.set_props('semantic-load-refresh', {data: 99})"
                    )
                refresh_response.value.finished()
                page.evaluate("() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
                playwright.expect(modal).to_be_hidden()
                active_preserved()

                # Cache-only cosine Load and scoped delete of the same text:
                # remove all cosine caches but keep the exact rerank result.
                open_dialog()
                filter_query("alpha")
                set_control("semantic-load-method", "cosine")
                order((shared_cosine,))
                _saved_row(page, shared_cosine).get_by_role("button", name="Load", exact=True).click()
                playwright.expect(modal).to_be_hidden()
                playwright.expect(page.locator("#nav-most-similar")).to_have_text("Most similar")
                playwright.expect(page.locator("#semantic-range-wrap")).to_be_visible()
                page.wait_for_function("!gecoWorking.busy")
                assert cache.find(shared, gid)["scores"] == np.linspace(0., 1., 20).tolist()
                assert calls == []
                open_dialog()
                filter_query("alpha")
                set_control("semantic-load-method", "cosine")
                order((shared_cosine,))
                confirm_delete(shared_cosine, accept=True)
                order()
                playwright.expect(listing).to_contain_text("match", ignore_case=True)
                assert cache.query_id(shared) is None
                assert cache.find_rerank(shared, model)["result_id"] == main_rid
                assert cache.find("Zulu", gid) is not None
                assert calls == []
                playwright.expect(modal).to_be_visible()
                close_dialog()
            finally:
                browser.close()



def test_expanded_semantic_query_editor_browser(tmp_path, monkeypatch):
    """One synchronized draft, with execution only through explicit Search."""
    playwright = pytest.importorskip("playwright.sync_api")
    from geometric_coder import CountGeometry, GeometricCoder, reranking
    from geometric_coder.ui.app import create_app
    from geometric_coder.ui.server import GeCoServer

    project = GeometricCoder.create(
        project_dir=tmp_path / "expanded-query.geco",
        data=pd.DataFrame({"id": list(range(20)), "text": [f"word {i}" for i in range(20)]}),
        keys=["id"], text="text", metadata=[],
        geometries={"lexical": CountGeometry(lemmatize=False, weighting="tfidf")},
    )
    cache = project.saved_semantic_searches
    gid = int(project.database.get_geometry_by_name("lexical")["geometry_id"])
    model = reranking.RERANK_MODELS[0][0]
    saved_query = "saved first line\nsaved second line"
    compact_query = "compact first line\ncompact second line"
    expanded_query = "expanded first line\nexpanded second line"
    rerank_query = "rerank first line\nrerank second line"
    vectors = np.linspace(0., 1., 20)
    saved_id = cache.store(saved_query, gid, vectors)
    cache.store(compact_query, gid, vectors)
    cache.store(expanded_query, gid, vectors)
    initial_catalog = cache.queries()
    cosine_calls = []
    model_loads = []
    scored_pairs = []

    def unexpected_cosine(*args, **kwargs):
        cosine_calls.append((args, kwargs))
        raise AssertionError("All cosine submissions in this fixture are cache hits")

    class Scorer:
        def predict(self, pairs, **kwargs):
            scored_pairs.extend(pairs)
            return np.array([float(text.split()[-1]) for _, text in pairs])

    def load_model(*args, **kwargs):
        model_loads.append((args, kwargs))
        return Scorer(), "a" * 40

    monkeypatch.setattr(project, "semantic_search", unexpected_cosine)
    monkeypatch.setattr(reranking, "_load_model", load_model)
    app = create_app(project, device="cpu")
    with GeCoServer(app, host="127.0.0.1", port=0).start() as server:
        with playwright.sync_playwright() as runner:
            browser = runner.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 1000})
            page.set_default_timeout(15000)
            # Count actual server submission requests, not only cache writes:
            # a duplicate cache-hit submission could otherwise go unnoticed.
            submissions = []

            def is_submission(request):
                if "/_dash-update-component" not in request.url or request.method != "POST":
                    return False
                payload = request.post_data_json or {}
                return "rerank-submitted-query.data" in payload.get("output", "")

            def record_submission(request):
                if is_submission(request):
                    submissions.append(request.post_data_json)

            page.on("request", record_submission)
            try:
                page.goto(server.url)
                compact = page.locator("#semantic-query")
                expanded = page.locator("#semantic-expanded-query")
                compact_option = page.locator("#semantic-rerank-option input")
                expanded_option = page.locator("#semantic-expanded-rerank-option input")
                modal = page.locator("#semantic-expanded-modal")
                expand = page.locator("#semantic-expand-open")
                config = page.locator("#rerank-modal")
                status = page.locator("#semantic-search-status")
                row = page.locator(".semantic-query-row")
                compact.wait_for(state="visible")
                initial_height = row.bounding_box()["height"]
                initial_editor_height = compact.bounding_box()["height"]

                def same_draft(query, rerank):
                    playwright.expect(compact).to_have_value(query)
                    playwright.expect(expanded).to_have_value(query)
                    for option in (compact_option, expanded_option):
                        if rerank:
                            playwright.expect(option).to_be_checked()
                        else:
                            playwright.expect(option).not_to_be_checked()

                def idle_draft():
                    assert submissions == []
                    assert cosine_calls == model_loads == scored_pairs == []
                    assert cache.queries() == initial_catalog
                    assert cache.rerank_results() == []
                    playwright.expect(config).to_be_hidden()
                    playwright.expect(status).to_have_text("")

                def open_editor(query, rerank):
                    expand.click()
                    playwright.expect(modal).to_be_visible()
                    same_draft(query, rerank)
                    playwright.expect(expanded).to_be_focused()

                def close_editor(query, rerank):
                    page.locator("#semantic-expanded-close").click()
                    playwright.expect(modal).to_be_hidden()
                    same_draft(query, rerank)
                    playwright.expect(expand).to_be_focused()

                def submit(action, expected_count, editor_id):
                    with page.expect_response(lambda r: is_submission(r.request)) as response:
                        action()
                    assert response.value.ok
                    response.value.finished()
                    assert len(submissions) == expected_count
                    assert editor_id + ".n_clicks" in submissions[-1]["changedPropIds"]

                def cosine_active(query):
                    playwright.expect(modal).to_be_hidden()
                    playwright.expect(config).to_be_hidden()
                    playwright.expect(page.locator("#semantic-range-wrap")).to_be_visible()
                    playwright.expect(page.locator("#nav-most-similar")).to_have_text("Most similar")
                    playwright.expect(page.locator("#nav-clear-colors")).to_be_visible()
                    page.wait_for_function("!gecoWorking.busy")
                    assert cache.find(query, gid)["scores"] == vectors.tolist()
                    assert cosine_calls == model_loads == scored_pairs == []
                    same_draft(query, False)

                # Compact typing and checkbox changes update the hidden editor
                # without changing the active search or opening any dialog.
                compact.fill("compact first line")
                compact_option.check()
                same_draft("compact first line", True)
                playwright.expect(modal).to_be_hidden()
                open_editor("compact first line", True)
                expanded.press("End")
                expanded.press("Enter")
                expanded.press_sequentially("compact second line")
                same_draft(compact_query, True)
                expanded_option.uncheck()
                same_draft(compact_query, False)
                playwright.expect(modal).to_be_visible()
                idle_draft()
                close_editor(compact_query, False)
                assert abs(row.bounding_box()["height"] - initial_height) <= 1
                assert abs(compact.bounding_box()["height"] - initial_editor_height) <= 1
                assert compact.evaluate("e => e.scrollHeight > e.clientHeight")
                idle_draft()
                open_editor(compact_query, False)
                close_editor(compact_query, False)
                idle_draft()

                # Real compact Enter must submit once, without inserting a
                # newline; repeated/composing keydowns must not submit.
                compact.focus()
                compact.dispatch_event("keydown", {"key": "Enter", "repeat": True})
                compact.dispatch_event("keydown", {"key": "Enter", "isComposing": True})
                same_draft(compact_query, False)
                idle_draft()
                submit(lambda: compact.press("Enter"), 1, "semantic-search-button")
                cosine_active(compact_query)

                # Immediate Search after a multiline edit uses the initiating
                # expanded editor's current value, not a delayed mirror.
                open_editor(compact_query, False)
                expanded.fill(expanded_query)
                submit(lambda: page.locator("#semantic-expanded-search").click(),
                       2, "semantic-expanded-search")
                cosine_active(expanded_query)
                assert len(submissions) == 2

                # A subsequent compact button submission uses the edited value
                # and checkbox, and opens the ordinary rerank configuration.
                compact.fill("compact rerank draft")
                compact_option.check()
                submit(lambda: page.locator("#semantic-search-button").click(),
                       3, "semantic-search-button")
                playwright.expect(config).to_be_visible()
                playwright.expect(page.locator("#rerank-query-preview")).to_have_text(
                    "compact rerank draft"
                )
                playwright.expect(modal).to_be_hidden()
                assert model_loads == scored_pairs == []
                page.locator("#rerank-cancel").click()
                playwright.expect(config).to_be_hidden()
                open_editor("compact rerank draft", True)
                expanded.fill(rerank_query)
                submit(lambda: page.locator("#semantic-expanded-search").click(),
                       4, "semantic-expanded-search")
                playwright.expect(modal).to_be_hidden()
                playwright.expect(config).to_be_visible()
                playwright.expect(page.locator("#rerank-query-preview")).to_have_text(rerank_query)
                same_draft(rerank_query, True)
                assert model_loads == scored_pairs == []
                assert cache.rerank_results() == []
                page.locator("#rerank-all input").check()
                page.locator("#rerank-run").click()
                playwright.expect(config).to_be_hidden()
                playwright.expect(status).to_contain_text("20/20")
                page.wait_for_function("!gecoWorking.busy")
                saved = cache.find_rerank(rerank_query, model)
                assert saved is not None
                assert saved["scores"] == [float(i) for i in range(20)]
                assert len(model_loads) == 1
                assert len(scored_pairs) == 20
                assert all(query == rerank_query for query, _ in scored_pairs)
                assert len(submissions) == 4
                assert cosine_calls == []

                # Saved Load and Clear colors are external compact value
                # changes. Neither may reopen the expanded editor or submit.
                page.locator("#semantic-load-open").click()
                _saved_row(page, saved_id).get_by_role("button", name="Load", exact=True).click()
                playwright.expect(page.locator("#semantic-load-modal")).to_be_hidden()
                same_draft(saved_query, True)
                playwright.expect(page.locator("#nav-most-similar")).to_have_text("Most similar")
                playwright.expect(modal).to_be_hidden()
                open_editor(saved_query, True)
                close_editor(saved_query, True)
                page.locator("#nav-clear-colors").click()
                same_draft("", True)
                playwright.expect(modal).to_be_hidden()
                playwright.expect(page.locator("#semantic-range-wrap")).to_be_hidden()
                playwright.expect(status).to_have_text("")
                open_editor("", True)
                expanded_option.uncheck()
                close_editor("", False)
                assert len(submissions) == 4
                assert len(model_loads) == 1
                assert len(scored_pairs) == 20
                assert cache.find_rerank(rerank_query, model) == saved
                assert cosine_calls == []
            finally:
                browser.close()
