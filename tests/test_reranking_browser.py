"""Real Explore rerank Run/Abort/Run and cache-only Load through Chromium."""
from __future__ import annotations

import threading

import numpy as np
import pandas as pd
import pytest


def test_reranking_browser(tmp_path, monkeypatch):
    playwright = pytest.importorskip("playwright.sync_api")
    from geometric_coder import CountGeometry, GeometricCoder, reranking
    from geometric_coder.ui.app import create_app
    from geometric_coder.ui.server import GeCoServer

    project = GeometricCoder.create(
        project_dir=tmp_path / "rerank.geco",
        data=pd.DataFrame({"id": list(range(20)), "text": [f"word {i}" for i in range(20)]}),
        keys=["id"], text="text", metadata=[],
        geometries={"lexical": CountGeometry(lemmatize=False, weighting="tfidf")},
    )
    cache = project.saved_semantic_searches
    model_id = reranking.RERANK_MODELS[0][0]
    cache.store_rerank(cache.capture_rerank("q", model_id), [0], [5.], provenance={})
    prior = cache.find_rerank("q", model_id)
    gate = threading.Event()
    entered = threading.Event()
    calls = []

    class Scorer:
        def predict(self, pairs, **kwargs):
            calls.extend(pairs)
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
            finally:
                gate.set()
                browser.close()
