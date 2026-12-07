/* Augment the existing delayed Dash spinner, never create a second overlay. */
(() => {
  "use strict";
  let active = null;
  let checkingAdmission = false;
  let visibleOverlay = null;
  let oldFocus = null;
  let inerted = [];
  const terminal = new Set(["succeeded", "failed", "canceled", "rejected", "unknown"]);
  const path = id => "/_geco/working/" + id;
  const text = (node, value) => {
    if (node.textContent !== value) node.textContent = value;
  };

  function restore() {
    for (const node of inerted) node.inert = false;
    inerted = [];
    if (visibleOverlay) {
      visibleOverlay.setAttribute("role", "status");
      visibleOverlay.removeAttribute("aria-modal");
      visibleOverlay.setAttribute("aria-live", "polite");
      visibleOverlay.setAttribute("aria-busy", "true");
      const fallback = document.getElementById("geco-app-shell");
      const target = oldFocus && oldFocus.isConnected ? oldFocus : fallback;
      if (target && document.activeElement !== target) {
        if (target === fallback && !target.hasAttribute("tabindex")) target.tabIndex = -1;
        target.focus({preventScroll: true});
      }
    }
    visibleOverlay = null;
    oldFocus = null;
  }

  function blockOutside(overlay) {
    if (visibleOverlay !== overlay) {
      restore();
      visibleOverlay = overlay;
      oldFocus = active.focus;
      overlay.tabIndex = -1;
      overlay.setAttribute("role", "dialog");
      overlay.setAttribute("aria-modal", "true");
      overlay.removeAttribute("aria-live");
      overlay.removeAttribute("aria-busy");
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
    stage.setAttribute("role", "status");
    stage.setAttribute("aria-live", "polite");
    stage.setAttribute("aria-atomic", "true");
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

  function visibleLoader() {
    const overlay = document.querySelector(".geco-working-overlay");
    return overlay && overlay.getClientRects().length &&
      getComputedStyle(overlay).visibility !== "hidden" ? overlay : null;
  }

  function render() {
    const overlay = visibleLoader();
    const visible = Boolean(overlay);
    if (!visible || !active || !active.snapshot) {
      restore();
      if (overlay) {
        const details = overlay.querySelector(".geco-working-details");
        if (details) details.hidden = true;
      }
      return;
    }
    const state = active.snapshot;
    if (state.state !== "pending" && !state.progress_enabled && !state.cancellable) {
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
    if (state.state === "pending") label = "Waiting for operation to start…";
    else if (state.state === "stopping") label = "Stopping at the next safe checkpoint…";
    else if (state.state === "committing") label = "Finishing — publication in progress";
    else if (terminal.has(state.state)) label = {
      succeeded: "Finishing…", failed: "Operation failed", canceled: "Canceled", rejected: "Request not admitted", unknown: "Operation status unavailable"
    }[state.state];
    else if (active.aborting) label = "Cancellation requested — awaiting confirmation…";
    else if (active.unconfirmed) label = "Cancellation not confirmed. Operation may still be running. Retry Abort.";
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
    text(abort, active.aborting ? "Requesting abort…" : active.unconfirmed && state.state === "running" ? "Retry Abort" : "Abort");
    const newlyVisible = visibleOverlay !== overlay;
    blockOutside(overlay);
    if (newlyVisible || !overlay.contains(document.activeElement)) {
      (!abort.hidden && !abort.disabled ? abort : overlay).focus({preventScroll: true});
    }
  }

  function acceptSnapshot(task, snapshot) {
    if (active !== task || !snapshot || snapshot.id !== task.id ||
        !["pending", "running", "stopping", "committing", ...terminal].includes(snapshot.state)) return false;
    const previous = task.snapshot?.state;
    // Delayed responses must not regress an acknowledged state.
    if (previous && (
        (terminal.has(previous) && previous !== snapshot.state) ||
        (previous !== "pending" && snapshot.state === "pending") ||
        (["stopping", "committing"].includes(previous) &&
          ["running", "stopping", "committing"].includes(snapshot.state) &&
          previous !== snapshot.state))) return false;
    task.snapshot = snapshot;
    if (snapshot.state !== "running") task.unconfirmed = false;
    return true;
  }

  function releaseTerminal(task) {
    if (active === task && task.snapshot && terminal.has(task.snapshot.state)) {
      // The operation is terminal, not necessarily the Dash callback. The
      // original Loading component still owns the viewport until its response.
      if (!visibleLoader()) {
        active = null;
        render();
      }
    }
  }

  async function reconcileUnknown(task, response, generation) {
    // Only the controller's definitive JSON response can retire a forgotten
    // registered identity. Network errors, proxy 404s and stale responses cannot.
    if (response.status !== 404) return;
    const body = await response.json();
    if (active !== task || generation !== task.generation ||
        body?.state !== "unknown") return;
    task.snapshot = {...task.snapshot, state: "unknown"};
    task.unconfirmed = false;
    render();
    releaseTerminal(task);
  }

  async function requestAbort() {
    const task = active;
    if (!task || !task.snapshot || task.aborting ||
        !task.snapshot.cancellable || task.snapshot.state !== "running") return;
    task.generation++;
    task.aborting = true;
    task.unconfirmed = false;
    render();
    try {
      const response = await fetch(path(task.id) + "/abort", {
        method: "POST", credentials: "same-origin", cache: "no-store",
        signal: AbortSignal.timeout(5000)
      });
      if (!response.ok || !acceptSnapshot(task, await response.json())) {
        throw new Error("Abort was not confirmed");
      }
      if (task.snapshot.state === "running") task.unconfirmed = true;
    } catch (_) {
      // Lost response does not tell us whether the server accepted Abort.
      task.unconfirmed = true;
    } finally {
      task.aborting = false;
      if (active === task) {
        render();
        releaseTerminal(task);
        void poll();
      }
    }
  }

  async function refreshStatus(task) {
    const generation = task.generation;
    try {
      const response = await fetch(path(task.id), {
        credentials: "same-origin", cache: "no-store",
        signal: AbortSignal.timeout(5000)
      });
      if (active !== task || task.aborting || generation !== task.generation) return;
      if (response.ok) {
        const snapshot = await response.json();
        if (active === task && !task.aborting && generation === task.generation) {
          acceptSnapshot(task, snapshot);
        }
      } else if (response.status === 404) {
        await reconcileUnknown(task, response, generation);
      }
    } catch (_) {
      // Transient network failure: preserve identity and retry.
    } finally {
      if (active === task) {
        render();
        releaseTerminal(task);
      }
    }
  }

  async function poll() {
    const task = active;
    if (!task || !task.registered || task.polling || task.aborting) return;
    if (task.snapshot && terminal.has(task.snapshot.state)) {
      render();
      releaseTerminal(task);
      return;
    }
    task.polling = true;
    try {
      await refreshStatus(task);
    } finally {
      task.polling = false;
    }
  }

  window.gecoWorking = {
    get busy() {
      if (active) releaseTerminal(active);
      return Boolean(active);
    },
    owns(id) {
      if (active) releaseTerminal(active);
      return Boolean(id && active && active.id === id);
    },
    async start() {
      // Guard before awaiting registration, including the 450ms loader delay.
      if (checkingAdmission) return null;
      if (window.gecoWorking.busy) {
        const prior = active;
        if (!prior.registered || prior.aborting || visibleLoader()) return null;
        // A fast Dash callback can finish and expose its controls before the
        // next status poll observes the terminal state. Check the correlated
        // server identity once at admission, even if an older poll is in flight.
        // Never discard a pending/running ticket or queue a second operation.
        checkingAdmission = true;
        try {
          await refreshStatus(prior);
        } finally {
          checkingAdmission = false;
        }
        if (window.gecoWorking.busy || visibleLoader()) return null;
      }
      const bytes = crypto.getRandomValues(new Uint8Array(16));
      const id = Array.from(bytes, byte => byte.toString(16).padStart(2, "0")).join("");
      const task = {id, snapshot: null, registered: false, polling: false,
        aborting: false, unconfirmed: false, generation: 0, focus: document.activeElement};
      active = task;
      try {
        const response = await fetch(path(id) + "/register", {
          method: "POST", credentials: "same-origin", cache: "no-store",
          signal: AbortSignal.timeout(5000)
        });
        if (!response.ok || !acceptSnapshot(task, await response.json()) ||
            task.snapshot.state !== "pending") throw new Error("Unable to register operation");
        task.registered = true;
        void poll();
        return id;
      } catch (_) {
        // No callback was submitted; retire any ticket created despite a lost response.
        navigator.sendBeacon(path(id) + "/discard");
        if (active === task) active = null;
        return null;
      }
    },
    async finish(id) {
      // A correlated callback result can retire a ticket that was never used.
      // It cannot detach a still-executing operation (e.g. rejected duplicate).
      const task = active;
      if (!task || task.id !== id || !task.registered) return;
      if (task.snapshot && terminal.has(task.snapshot.state)) { releaseTerminal(task); return; }
      const generation = ++task.generation;
      try {
        const response = await fetch(path(id) + "/discard", {
          method: "POST", credentials: "same-origin", cache: "no-store",
          signal: AbortSignal.timeout(5000)
        });
        if (active !== task || generation !== task.generation) return;
        if (response.ok) {
          const snapshot = await response.json();
          if (generation === task.generation) acceptSnapshot(task, snapshot);
        } else if (response.status === 404) await reconcileUnknown(task, response, generation);
      } catch (_) {
        // Polling / ticket expiry still recovers from an absent response.
      } finally {
        render();
        releaseTerminal(task);
      }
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
      navigator.sendBeacon(path(active.id) + "/discard");
    }
    active = null;
    restore();
  });
  function init() {
    // Legacy callbacks do not opt in. Do not inspect layout on their
    // (potentially frequent Plotly/Dash) DOM mutations.
    new MutationObserver(() => {
      if (active || visibleOverlay) render();
    }).observe(document.body, {
      childList: true, subtree: true, attributes: true,
      attributeFilter: ["class", "style"]
    });
    setInterval(poll, 200);
  }
  if (document.body) init();
  else document.addEventListener("DOMContentLoaded", init, {once: true});
})();
