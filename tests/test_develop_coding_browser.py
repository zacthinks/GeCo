"""Live researcher-path coverage for Develop and Construct Center controls."""
from __future__ import annotations

import shutil
import threading

import pandas as pd
import pytest
from werkzeug.serving import make_server


def test_develop_coding_browser(tmp_path):
    playwright = pytest.importorskip("playwright.sync_api")
    chrome = next((p for n in ("google-chrome", "chromium", "chromium-browser")
                   if (p := shutil.which(n))), None)
    if chrome is None:
        pytest.skip("Chrome/Chromium unavailable")
    from geometric_coder import CountGeometry, GeometricCoder
    from geometric_coder.ui.app import create_app

    project = GeometricCoder.create(
        project_dir=tmp_path / "develop-browser.geco",
        data=pd.DataFrame({"key": list(range(12)),
                           "text": [f"observation {i} {'clear' if i % 2 else 'weak'}" for i in range(12)]}),
        keys=["key"], text="text", metadata=[],
        geometries={"lexical": CountGeometry(lemmatize=False, weighting="tfidf")},
    )
    code = project.create_code("Browser Code", "# Code heading\n\n- **Code evidence**")
    project.ensure_default_classifier_specs(code_id=code)
    scale = project.create_scale("Browser Scale", "# Scale heading\n\n- **Scale evidence**")
    session = int(project.sessions()[0]["session_id"])
    project.patch_session_state(session, {
        "workspace": "focus", "focus_construct_id": code, "focus_code_id": code,
        "focus_auto_retrain": False,
    })
    app = create_app(project)
    server = make_server("127.0.0.1", 0, app.server, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with playwright.sync_playwright() as runner:
            browser = runner.chromium.launch(executable_path=chrome, headless=True, args=["--no-sandbox"])
            try:
                page = browser.new_page(viewport={"width": 1440, "height": 1100})
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))

                def select(identifier, label):
                    page.locator(identifier).click()
                    # Other mounted workspaces contain identical, hidden labels.
                    option = page.get_by_text(label, exact=True).and_(page.locator(":visible:not(button)"))
                    option.last.click()

                def shown(identifier, label):
                    page.wait_for_function(
                        "([id, text]) => document.querySelector(id)?.innerText.trim() === text",
                        arg=[identifier, label],
                    )

                def focus_key():
                    return page.locator("#focus-focal-key").inner_text()

                page.goto(f"http://127.0.0.1:{server.server_port}/")
                page.get_by_text("Develop", exact=True).first.click()
                page.locator("#focus-code-definition h1").wait_for()
                assert page.locator("#focus-code-definition h1").inner_text() == "Code heading"
                assert page.locator("#focus-code-definition li strong").inner_text() == "Code evidence"
                shown("#focus-auto-next", "Off")
                page.locator("#focus-random").click()
                page.wait_for_function("() => document.querySelector('#focus-recommendation-status')?.innerText.includes('Opened unit')")
                page.wait_for_function("() => document.querySelector('#focus-focal-key')?.innerText.includes('key:')")
                focal = focus_key()
                page.locator("#focus-label-positive").click()
                page.wait_for_function("() => document.querySelector('#focus-annotation-status')?.innerText.includes('Judgment saved')")
                assert focus_key() == focal
                select("#focus-auto-next", "Most uncertain")
                select("#focus-recommendation-source", "Selected committee")
                shown("#focus-auto-next", "Most uncertain")
                select("#focus-auto-next", "Greatest disagreement")
                shown("#focus-auto-next", "Greatest disagreement")
                select("#focus-recommendation-source", "Active classifier")
                shown("#focus-auto-next", "Off")
                select("#focus-recommendation-source", "Selected committee")
                shown("#focus-auto-next", "Off")
                assert focus_key() == focal
                select("#focus-recommendation-source", "Active classifier")
                select("#focus-auto-next", "Random")
                shown("#focus-auto-next", "Random")
                assert focus_key() == focal
                page.locator("#focus-label-negative").click()
                page.wait_for_function(
                    "old => document.querySelector('#focus-focal-key')?.innerText !== old",
                    arg=focal,
                )
                assert len(project.current_annotations(code)) == 1
                assert project.current_annotations(code)[0]["value"] == "negative"
                second = focus_key()
                page.locator("#focus-random").click()
                page.wait_for_function(
                    "old => document.querySelector('#focus-focal-key')?.innerText !== old",
                    arg=second,
                )

                page.get_by_text("Constructs", exact=True).first.click()
                page.locator("#code-center-table tr").filter(has_text="Browser Code").locator('input[type="radio"]').check()
                shown("#code-center-judgment-filter", "Present")
                select("#code-center-judgment-filter", "Absent")
                shown("#code-center-judgment-filter", "Absent")
                page.wait_for_function("() => document.querySelector('#code-center-units-table')?.innerText.includes('observation')")
                select("#code-center-judgment-filter", "Unsure")
                shown("#code-center-judgment-filter", "Unsure")
                page.wait_for_function("() => { const table = document.querySelector('#code-center-units-table'); return table && !table.innerText.includes('observation'); }")

                page.get_by_text("Develop", exact=True).first.click()
                select("#focus-construct-dropdown", "Browser Scale · Scale")
                page.locator("#focus-scale-top-summary h1").wait_for()
                assert page.locator("#focus-scale-top-summary h1").inner_text() == "Scale heading"
                shown("#scale-auto-next", "Off")
                page.locator("#scale-auto-train input").uncheck()
                page.locator("#scale-judge-first").click()
                page.wait_for_function("() => document.querySelector('#scale-saved-indicator')?.innerText.includes('Saved')")
                before = project.database.get_session(session)["state"]["scale_comparison_task"]
                assert before["status"] == "saved"
                select("#scale-auto-next", "Next pair")
                shown("#scale-auto-next", "Next pair")
                assert project.database.get_session(session)["state"]["scale_comparison_task"] == before
                page.locator("#scale-judge-second").click()
                page.wait_for_function("() => document.querySelector('#scale-saved-indicator')?.innerText === ''")
                after = project.database.get_session(session)["state"]["scale_comparison_task"]
                assert after["status"] == "ready"
                assert {after["first"], after["second"]} != {before["first"], before["second"]}
                assert after["acquisition"]["strategy"] == "random"
                assert not errors
            finally:
                browser.close()
    finally:
        server.shutdown()
        thread.join(timeout=5)
