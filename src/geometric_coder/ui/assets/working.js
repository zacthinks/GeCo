/* Augment the existing delayed Dash spinner, never create a second overlay. */
(() => {
  "use strict";
  let active = null;
  let visibleOverlay = null;
  let oldFocus = null;
  let inerted = [];
  const terminal = new Set(["succeeded", "failed", "canceled"]);
  const path = id => "/_geco/working/" + id;
  const text = (node, value) => {
    if (node.textContent !== value) node.textContent = value;
  };

  function restore() {
    for (const node of inerted) node.inert = false;
    inerted = [];
    if (visibleOverlay && oldFocus && oldFocus.isConnected &&
        document.activeElement !== oldFocus) oldFocus.focus({preventScroll: true});
    visibleOverlay = null;
    oldFocus = null;
  }

  function blockOutside(overlay) {
    if (visibleOverlay !== overlay) {
      restore();
      visibleOverlay = overlay;
      oldFocus = document.activeElement;
      overlay.tabIndex = -1;
    }
    // Inert only siblings of the overlay/ancestors, never the overlay itself.
    for (let node = overlay; node && node !== document.body; node = node.parentElement) {
      if (!node.parentElement) break;
      for (const sibling of node.parentElement.children) {
        if (sibling !== node && !sibling.inert &&
            sibling instanceof HTMLElement &&
            !["SCRIPT", "STYLE", "LINK"].includes(sibling.tagName)) {
          sibling.inert = true;
          inerted.push(sibling);
        }
      }
    }
  }

  function controls(card) {
    let root = card.querySelector(".geco-working-details");
    if (root) return root;
    root = document.createElement("div");
    root.className = "geco-working-details";
    const stage = document.createElement("span");
    stage.className = "geco-working-stage";
    const bar = document.createElement("progress");
    bar.className = "geco-working-progress";
    bar.setAttribute("aria-label", "Operation progress");
    const abort = document.createElement("button");
    abort.className = "geco-working-abort";
    abort.type = "button";
    abort.textContent = "Abort";
    abort.addEventListener("click", requestAbort);
    root.append(stage, bar, abort);
    card.append(root);
    return root;
  }

  function render() {
    const overlay = document.querySelector(".geco-working-overlay");
    const visible = overlay && overlay.getClientRects().length &&
      getComputedStyle(overlay).visibility !== "hidden";
    if (active && visible) active.seenOverlay = true;
    if (!visible || !active || !active.snapshot) {
      restore();
      if (overlay) {
        const details = overlay.querySelector(".geco-working-details");
        if (details) details.hidden = true;
      }
      if (active && !visible && (active.seenOverlay ||
          (active.snapshot && terminal.has(active.snapshot.state)))) active = null;
      return;
    }
    const state = active.snapshot;
    if (!state.progress_enabled && !state.cancellable) {
      const details = overlay.querySelector(".geco-working-details");
      if (details) details.hidden = true;
      restore();
      return;
    }
    const card = overlay.querySelector(".geco-working-card");
    if (!card) return;
    const root = controls(card);
    root.hidden = false;
    const stage = root.querySelector(".geco-working-stage");
    const bar = root.querySelector("progress");
    const abort = root.querySelector("button");
    const counts = state.completed !== null && state.total !== null;
    let label = "";
    if (state.state === "stopping") label = "Stopping at the next safe checkpoint…";
    else if (state.state === "committing") label = "Finishing — publication in progress";
    else if (terminal.has(state.state)) label = {
      succeeded: "Finishing…", failed: "Operation failed", canceled: "Canceled"
    }[state.state];
    else if (state.progress_enabled && state.stage) {
      label = state.stage + (counts
        ? " — " + state.completed + " / " + state.total + (state.unit ? " " + state.unit : "")
        : "");
    }
    text(stage, label);
    stage.hidden = !label;
    bar.hidden = !state.progress_enabled || state.state !== "running";
    if (counts) {
      if (bar.max !== state.total) bar.max = state.total;
      if (bar.value !== state.completed || !bar.hasAttribute("value")) bar.value = state.completed;
    } else if (bar.hasAttribute("value")) bar.removeAttribute("value");
    abort.hidden = !state.cancellable;
    abort.disabled = state.state !== "running" || active.aborting;
    text(abort, active.aborting ? "Requesting abort…" : "Abort");
    const newlyVisible = visibleOverlay !== overlay;
    blockOutside(overlay);
    if (newlyVisible || !overlay.contains(document.activeElement)) {
      (!abort.hidden && !abort.disabled ? abort : overlay).focus({preventScroll: true});
    }
  }

  async function requestAbort() {
    const task = active;
    if (!task || !task.snapshot || task.aborting ||
        !task.snapshot.cancellable || task.snapshot.state !== "running") return;
    task.generation++;
    task.aborting = true;
    render();
    try {
      // Polls are ignored while this request is in flight; the next poll refreshes.
      const response = await fetch(path(task.id) + "/abort", {
        method: "POST", credentials: "same-origin", cache: "no-store",
        signal: AbortSignal.timeout(5000)
      });
      if (response.ok && active === task) task.snapshot = await response.json();
    } catch (_) {
      // The next heartbeat retries status; never pretend a failed Abort succeeded.
    } finally {
      task.aborting = false;
      if (active === task) render();
    }
  }

  async function poll() {
    const task = active;
    if (!task || task.polling || task.aborting ||
        (task.snapshot && terminal.has(task.snapshot.state))) {
      render();
      return;
    }
    task.polling = true;
    const generation = task.generation;
    try {
      const response = await fetch(path(task.id), {
        credentials: "same-origin", cache: "no-store",
        signal: AbortSignal.timeout(5000)
      });
      if (active !== task || task.aborting || generation !== task.generation) return;
      if (response.ok) {
        const snapshot = await response.json();
        if (active === task && !task.aborting && generation === task.generation &&
            snapshot.id === task.id) task.snapshot = snapshot;
      } else if (response.status === 404 && Date.now() - task.started > 10000) {
        // Rejected callback, or an expired terminal record; do not decorate another run.
        active = null;
      }
    } catch (_) {
      // Transient network failure: preserve current state and retry.
    } finally {
      task.polling = false;
      render();
    }
  }

  window.gecoWorking = {
    start() {
      const bytes = crypto.getRandomValues(new Uint8Array(16));
      const id = Array.from(bytes, byte => byte.toString(16).padStart(2, "0")).join("");
      active = {id, started: Date.now(), snapshot: null, polling: false,
        aborting: false, generation: 0, seenOverlay: false};
      render();
      void poll();
      return id;
    }
  };
  document.addEventListener("keydown", event => {
    if (!visibleOverlay || event.key !== "Tab") return;
    event.preventDefault();
    const button = visibleOverlay.querySelector(".geco-working-abort:not([hidden]):not(:disabled)");
    (button || visibleOverlay).focus({preventScroll: true});
  }, true);
  window.addEventListener("pagehide", () => {
    if (active && (!active.snapshot || !terminal.has(active.snapshot.state))) {
      navigator.sendBeacon(path(active.id) + "/abort");
    }
    active = null;
    restore();
  });
  function init() {
    new MutationObserver(render).observe(document.body, {
      childList: true, subtree: true, attributes: true,
      attributeFilter: ["class", "style"]
    });
    setInterval(poll, 200);
  }
  if (document.body) init();
  else document.addEventListener("DOMContentLoaded", init, {once: true});
})();
