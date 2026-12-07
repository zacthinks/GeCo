/* Preserve compact Enter-to-search while allowing the shared query to
 * contain literal newlines entered in the expanded textarea. */
document.addEventListener("keydown", (event) => {
    if (event.target?.id !== "semantic-query" || event.key !== "Enter" ||
        event.isComposing || event.keyCode === 229) {
        return;
    }
    event.preventDefault();
    if (!event.repeat) {
        document.getElementById("semantic-search-button")?.click();
    }
});

/* Clamp every query, then suppress disclosure controls for rows whose
 * complete text already fits. Measure after rendering and on width changes,
 * rather than guessing from character count or language. Native details
 * remains a fully functional fallback if measurement is unavailable. */
(function observeSavedQueries() {
    function attach(list) {
        let scheduled = false;
        function measure() {
            scheduled = false;
            if (!list.getClientRects().length) return;
            for (const details of list.querySelectorAll(".semantic-load-query-details:not([open])")) {
                const title = details.querySelector(".semantic-load-query-title");
                if (!title || !title.clientHeight) continue;
                const fits = title.scrollHeight <= title.clientHeight + 1;
                details.dataset.queryFits = String(fits);
                const summary = details.querySelector("summary");
                if (fits) summary?.setAttribute("tabindex", "-1");
                else summary?.removeAttribute("tabindex");
            }
        }
        function schedule() {
            if (scheduled) return;
            scheduled = true;
            requestAnimationFrame(measure);
        }
        const mutation = new MutationObserver(schedule);
        mutation.observe(list, {childList: true, subtree: true, characterData: true});
        if (typeof ResizeObserver !== "undefined") {
            new ResizeObserver(schedule).observe(list);
        } else {
            window.addEventListener("resize", schedule);
        }
        list.addEventListener("toggle", schedule, true);
        list.addEventListener("click", (event) => {
            const summary = event.target.closest?.("summary");
            if (summary?.parentElement?.dataset.queryFits === "true" &&
                !summary.parentElement.open) {
                event.preventDefault();
            }
        });
        schedule();
    }
    function findList() {
        return document.getElementById("semantic-load-list");
    }
    const existing = findList();
    if (existing) {
        attach(existing);
        return;
    }
    // Dash mounts its initial layout after loading the asset scripts.
    const initial = new MutationObserver(() => {
        const list = findList();
        if (list) {
            initial.disconnect();
            attach(list);
        }
    });
    initial.observe(document.documentElement, {childList: true, subtree: true});
})();
