"""Application factory and CLI entrypoint for PulseLab Studio (3-zone Dash workbench)."""

from __future__ import annotations

import argparse
import base64
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any

import dash
import dash_mantine_components as dmc
from werkzeug.serving import make_server

from pulselab_studio.callbacks import register_callbacks
from pulselab_studio.layout import build_layout
from pulselab_studio.models import SessionStore
from pulselab_studio.project_io import load_project_file
from pulselab_studio.theme import STUDIO_THEMES, resolve_theme

REQUIRED_REACT_VERSION = "19.2.4"

# Inject a tiny, non-intrusive top-left activity indicator hooked into Dash callback requests.
_STUDIO_INDEX_STRING = """<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>
            @keyframes pl-spin {
                from { transform: rotate(0deg); }
                to { transform: rotate(360deg); }
            }
            #studio-busy-indicator {
                display: inline-flex;
                align-items: center;
                gap: 5px;
                padding: 2px 7px;
                border-radius: 999px;
                background: var(--pl-busy-bg, rgba(51, 154, 240, 0.16));
                border: 1px solid var(--pl-busy-border, rgba(116, 192, 252, 0.45));
                color: var(--pl-busy-text, #a5d8ff);
                font-size: 11px;
                font-weight: 600;
                line-height: 1;
                opacity: 0;
                pointer-events: none;
                transition: opacity 120ms ease;
                white-space: nowrap;
            }
            #studio-busy-indicator.pl-busy {
                opacity: 1;
            }
            .pl-busy-spinner {
                width: 10px;
                height: 10px;
                border: 2px solid var(--pl-busy-border, rgba(116, 192, 252, 0.45));
                border-top-color: var(--pl-busy-text, #a5d8ff);
                border-radius: 50%;
                animation: pl-spin 0.7s linear infinite;
                display: inline-block;
            }
            #studio-theme-root {
                min-height: 100vh;
                background-color: var(--pl-bg-app);
                color: var(--pl-text);
            }
            .pl-md-note p {
                margin: 0.25em 0;
            }
            /* Modern top header toolbar & pill groups */
            .pl-header-bar {
                background: var(--pl-bg-surface);
                border-bottom: 1px solid var(--pl-border);
            }
            .pl-header-pill {
                display: inline-flex;
                align-items: center;
                gap: 4px;
                padding: 3px 5px;
                border-radius: 9px;
                background: var(--pl-bg-subtle);
                border: 1px solid var(--pl-border);
                min-height: 34px;
                box-sizing: border-box;
            }
            .pl-header-sep {
                width: 1px;
                height: 18px;
                background: var(--pl-border);
                margin: 0 3px;
                flex-shrink: 0;
            }
            .pl-tab-scroll {
                display: flex;
                align-items: center;
                gap: 3px;
                max-width: 34vw;
                overflow-x: auto;
                scrollbar-width: none;
            }
            .pl-tab-scroll::-webkit-scrollbar {
                display: none;
            }
            .pl-brand-dot {
                width: 8px;
                height: 8px;
                border-radius: 50%;
                background: linear-gradient(135deg, #339af0, #5c7cfa);
                box-shadow: 0 0 8px rgba(51, 154, 240, 0.55);
                display: inline-block;
                flex-shrink: 0;
            }
            .pl-tab-count {
                display: inline-flex;
                align-items: center;
                justify-content: center;
                min-width: 17px;
                height: 15px;
                padding: 0 5px;
                margin-left: 6px;
                border-radius: 999px;
                font-size: 10px;
                font-weight: 700;
                line-height: 1;
                background: rgba(255, 255, 255, 0.20);
            }
            .pl-tab-btn-inactive .pl-tab-count {
                background: var(--pl-bg-surface);
                color: var(--pl-text-muted);
                border: 1px solid var(--pl-border);
            }
            /* Non-intrusive sidebar resize handles (invisible at rest, subtle accent on hover/drag) */
            .pl-resize-handle {
                position: absolute;
                top: 0;
                bottom: 0;
                width: 6px;
                cursor: col-resize;
                z-index: 300;
                background: transparent;
                touch-action: none;
            }
            .pl-resize-handle::after {
                content: "";
                position: absolute;
                top: 0;
                bottom: 0;
                left: 2px;
                width: 2px;
                background: transparent;
                transition: background-color 140ms ease;
            }
            .pl-resize-handle:hover::after,
            .pl-resize-handle.pl-resizing::after {
                background: rgba(77, 171, 247, 0.55);
            }
            #pl-resize-left {
                right: -3px;
            }
            #pl-resize-right {
                left: -3px;
            }
            body.pl-col-resizing,
            body.pl-col-resizing * {
                cursor: col-resize !important;
                user-select: none !important;
            }
            /* Pipeline drag-and-drop reorder cues */
            .pl-pipe-item {
                position: relative;
                transition: opacity 120ms ease;
            }
            .pl-pipe-grip {
                cursor: grab;
                color: var(--pl-text-dim, #98a2b3);
                font-size: 12px;
                line-height: 1;
                padding: 2px 3px;
                user-select: none;
                opacity: 0.55;
                transition: opacity 120ms ease;
            }
            .pl-pipe-item:hover .pl-pipe-grip {
                opacity: 1;
            }
            .pl-pipe-item.pl-pipe-dragging {
                opacity: 0.42;
            }
            .pl-pipe-item.pl-pipe-drop-before::before,
            .pl-pipe-item.pl-pipe-drop-after::after {
                content: "";
                position: absolute;
                left: 2px;
                right: 2px;
                height: 2px;
                background: #339af0;
                border-radius: 2px;
                pointer-events: none;
                z-index: 10;
            }
            .pl-pipe-item.pl-pipe-drop-before::before {
                top: -4px;
            }
            .pl-pipe-item.pl-pipe-drop-after::after {
                bottom: -4px;
            }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
            <script>
                (function () {
                    var active = 0;
                    var showTimer = null;
                    function setBusy(on) {
                        var el = document.getElementById("studio-busy-indicator");
                        if (!el) return;
                        if (on) {
                            el.classList.add("pl-busy");
                            el.setAttribute("aria-busy", "true");
                        } else {
                            el.classList.remove("pl-busy");
                            el.setAttribute("aria-busy", "false");
                        }
                    }
                    function onStart() {
                        active += 1;
                        if (active === 1 && !showTimer) {
                            showTimer = window.setTimeout(function () {
                                showTimer = null;
                                if (active > 0) setBusy(true);
                            }, 120);
                        }
                    }
                    function onDone() {
                        active = Math.max(0, active - 1);
                        if (active === 0) {
                            if (showTimer) {
                                window.clearTimeout(showTimer);
                                showTimer = null;
                            }
                            setBusy(false);
                        }
                    }
                    function isDashCallback(url) {
                        return typeof url === "string" && url.indexOf("_dash-update-component") !== -1;
                    }
                    if (window.fetch) {
                        var origFetch = window.fetch.bind(window);
                        window.fetch = function (input, init) {
                            var url = typeof input === "string" ? input : (input && input.url ? input.url : "");
                            if (!isDashCallback(url)) {
                                return origFetch(input, init);
                            }
                            onStart();
                            return origFetch(input, init).then(
                                function (resp) { onDone(); return resp; },
                                function (err) { onDone(); throw err; }
                            );
                        };
                    }
                    if (window.XMLHttpRequest) {
                        var origOpen = XMLHttpRequest.prototype.open;
                        var origSend = XMLHttpRequest.prototype.send;
                        XMLHttpRequest.prototype.open = function (method, url) {
                            this._plDashCb = isDashCallback(String(url || ""));
                            return origOpen.apply(this, arguments);
                        };
                        XMLHttpRequest.prototype.send = function () {
                            if (this._plDashCb) {
                                onStart();
                                this.addEventListener("loadend", onDone, { once: true });
                            }
                            return origSend.apply(this, arguments);
                        };
                    }
                    // Native OS Save dialog bridge for --desktop mode.
                    // Dash's dcc.Download uses FileSaver.js, which triggers anchor.dispatchEvent(new MouseEvent("click"))
                    // rather than anchor.click(), while Plotly image export uses anchor.click().
                    // Intercept URL.createObjectURL + dispatchEvent + click + capture clicks so ALL downloads work on Linux Qt/GTK WebViews.
                    var blobMap = new Map();
                    if (window.URL && typeof URL.createObjectURL === "function") {
                        var origCreateObjUrl = URL.createObjectURL.bind(URL);
                        URL.createObjectURL = function (obj) {
                            var u = origCreateObjUrl(obj);
                            if (obj && typeof Blob !== "undefined" && obj instanceof Blob) {
                                blobMap.set(u, obj);
                            }
                            return u;
                        };
                        if (typeof URL.revokeObjectURL === "function") {
                            var origRevokeObjUrl = URL.revokeObjectURL.bind(URL);
                            URL.revokeObjectURL = function (u) {
                                window.setTimeout(function () { blobMap.delete(u); }, 2500);
                                return origRevokeObjUrl(u);
                            };
                        }
                    }

                    function readBlobAsBase64(blob) {
                        return new Promise(function (resolve, reject) {
                            var reader = new FileReader();
                            reader.onloadend = function () {
                                var res = String(reader.result || "");
                                var idx = res.indexOf(",");
                                resolve(idx >= 0 ? res.slice(idx + 1) : res);
                            };
                            reader.onerror = reject;
                            reader.readAsDataURL(blob);
                        });
                    }

                    function handleDesktopDownload(anchor) {
                        if (!anchor) return false;
                        var api = window.pywebview && window.pywebview.api;
                        if (!api || typeof api.save_downloaded_file !== "function") return false;
                        var hasDl = (anchor.hasAttribute && anchor.hasAttribute("download")) || Boolean(anchor.download);
                        if (!hasDl) return false;
                        var href = (anchor.getAttribute && anchor.getAttribute("href")) || anchor.href || "";
                        if (href.indexOf("blob:") !== 0 && href.indexOf("data:") !== 0) return false;

                        var filename = anchor.download || (anchor.getAttribute && anchor.getAttribute("download")) || "pulselab_export";
                        if (href.indexOf("data:") === 0) {
                            var comma = href.indexOf(",");
                            var header = comma >= 0 ? href.slice(0, comma) : "";
                            var payload = comma >= 0 ? href.slice(comma + 1) : href;
                            var b64Promise;
                            if (header.indexOf(";base64") !== -1) {
                                b64Promise = Promise.resolve(payload);
                            } else {
                                b64Promise = readBlobAsBase64(new Blob([decodeURIComponent(payload)]));
                            }
                            b64Promise
                                .then(function (b64) { return api.save_downloaded_file(filename, b64); })
                                .catch(function (err) { console.error("PulseLab desktop download error:", err); });
                            return true;
                        }

                        var cachedBlob = blobMap.get(href);
                        var blobPromise = cachedBlob
                            ? Promise.resolve(cachedBlob)
                            : fetch(href).then(function (r) { return r.blob(); });
                        blobPromise
                            .then(readBlobAsBase64)
                            .then(function (b64) { return api.save_downloaded_file(filename, b64); })
                            .catch(function (err) { console.error("PulseLab desktop download error:", err); });
                        return true;
                    }

                    if (window.EventTarget && EventTarget.prototype && EventTarget.prototype.dispatchEvent) {
                        var origDispatchEvent = EventTarget.prototype.dispatchEvent;
                        EventTarget.prototype.dispatchEvent = function (ev) {
                            if (
                                ev &&
                                ev.type === "click" &&
                                this &&
                                String(this.tagName || "").toUpperCase() === "A" &&
                                handleDesktopDownload(this)
                            ) {
                                return false;
                            }
                            return origDispatchEvent.apply(this, arguments);
                        };
                    }
                    if (window.HTMLAnchorElement && HTMLAnchorElement.prototype && HTMLAnchorElement.prototype.click) {
                        var origAnchorClick = HTMLAnchorElement.prototype.click;
                        HTMLAnchorElement.prototype.click = function () {
                            if (handleDesktopDownload(this)) {
                                return;
                            }
                            return origAnchorClick.apply(this, arguments);
                        };
                    }
                    document.addEventListener(
                        "click",
                        function (ev) {
                            var target = ev.target;
                            var anchor = target && target.closest ? target.closest("a[download]") : null;
                            if (anchor && handleDesktopDownload(anchor)) {
                                ev.preventDefault();
                                ev.stopImmediatePropagation();
                            }
                        },
                        true
                    );

                    // Press Enter inside the top-bar tab rename input to rename the active tab immediately
                    document.addEventListener(
                        "keydown",
                        function (ev) {
                            if (!ev || ev.key !== "Enter" || ev.isComposing) return;
                            var target = ev.target;
                            if (!target || target.id !== "input-rename-tab") return;
                            var renameBtn = document.getElementById("btn-rename-tab");
                            if (!renameBtn || renameBtn.disabled) return;
                            ev.preventDefault();
                            window.setTimeout(function () {
                                var btn = document.getElementById("btn-rename-tab");
                                if (btn && !btn.disabled) btn.click();
                            }, 30);
                        },
                        true
                    );

                    // Auto-focus & highlight Section/Note Title immediately after adding a section_note block
                    function tryAutofocusSectionTitle() {
                        var inspector = document.getElementById("inspector-container");
                        if (!inspector) return;
                        var node = inspector.querySelector(".pl-autofocus-title");
                        if (!node) return;
                        var match = String(node.className || "").match(/pl-af-[A-Za-z0-9_-]+/);
                        var token = match ? match[0] : "1";
                        if (node.dataset.plAutofocused === token) return;
                        var inp =
                            String(node.tagName || "").toUpperCase() === "INPUT"
                                ? node
                                : node.querySelector("input");
                        if (!inp) return;
                        node.dataset.plAutofocused = token;
                        window.setTimeout(function () {
                            try {
                                inp.focus({ preventScroll: false });
                                if (typeof inp.select === "function") inp.select();
                            } catch (_e) {}
                        }, 40);
                    }
                    if (typeof MutationObserver === "function") {
                        var plAutofocusObserver = new MutationObserver(tryAutofocusSectionTitle);
                        if (document.body) {
                            plAutofocusObserver.observe(document.body, {
                                childList: true,
                                subtree: true,
                                attributes: true,
                                attributeFilter: ["class"],
                            });
                        }
                    }

                    // Press Enter while editing a block in the Right Settings inspector to apply settings
                    document.addEventListener(
                        "keydown",
                        function (ev) {
                            if (!ev || ev.key !== "Enter" || ev.isComposing) return;
                            var target = ev.target;
                            if (!target || !target.closest) return;
                            var inspector = target.closest("#inspector-container");
                            if (!inspector) return;
                            var tag = String(target.tagName || "").toUpperCase();
                            if (tag === "TEXTAREA" && !(ev.ctrlKey || ev.metaKey)) return;
                            if (tag === "BUTTON" || tag === "A") return;
                            // Do not hijack Enter when selecting an item from an open Mantine Select/MultiSelect dropdown
                            if (
                                target.getAttribute &&
                                (target.getAttribute("aria-expanded") === "true" ||
                                    target.getAttribute("aria-autocomplete") === "list")
                            ) {
                                var openDropdown = document.querySelector(".mantine-Combobox-dropdown, [role='listbox']");
                                if (openDropdown && openDropdown.offsetParent !== null) return;
                            }
                            var applyBtn = document.getElementById("btn-apply-inspector");
                            if (!applyBtn || applyBtn.offsetParent === null || applyBtn.disabled) return;
                            ev.preventDefault();
                            if (typeof target.blur === "function") {
                                try { target.blur(); } catch (_e) {}
                            }
                            window.setTimeout(function () {
                                var btn = document.getElementById("btn-apply-inspector");
                                if (btn && btn.offsetParent !== null && !btn.disabled) {
                                    btn.click();
                                }
                            }, 60);
                        },
                        true
                    );

                    // Non-intrusive resizable left/right sidebars (drag inner edge; double-click to reset)
                    var DEFAULT_LEFT_W = 320;
                    var DEFAULT_RIGHT_W = 355;
                    var curLeftW = DEFAULT_LEFT_W;
                    var curRightW = DEFAULT_RIGHT_W;
                    try {
                        var sL = parseInt(window.localStorage.getItem("pl_sidebar_left_w") || "", 10);
                        var sR = parseInt(window.localStorage.getItem("pl_sidebar_right_w") || "", 10);
                        if (isFinite(sL) && sL >= 220 && sL <= 600) curLeftW = sL;
                        if (isFinite(sR) && sR >= 240 && sR <= 640) curRightW = sR;
                    } catch (_e) {}

                    function applyShellWidthVars(side, px, dragging) {
                        var shell = document.getElementById("studio-appshell");
                        if (!shell) return;
                        if (dragging) {
                            shell.style.setProperty("--app-shell-transition-duration", "0ms");
                        } else {
                            shell.style.removeProperty("--app-shell-transition-duration");
                        }
                        if (side === "left") {
                            shell.style.setProperty("--app-shell-navbar-width", px + "px");
                            shell.style.setProperty("--app-shell-navbar-offset", px + "px");
                            shell.style.setProperty("--app-shell-navbar-grid-width", px + "px");
                        } else if (side === "right") {
                            shell.style.setProperty("--app-shell-aside-width", px + "px");
                            shell.style.setProperty("--app-shell-aside-offset", px + "px");
                            shell.style.setProperty("--app-shell-aside-grid-width", px + "px");
                        }
                    }

                    function clearInlineShellVars(side) {
                        var shell = document.getElementById("studio-appshell");
                        if (!shell) return;
                        shell.style.removeProperty("--app-shell-transition-duration");
                        if (side === "left") {
                            shell.style.removeProperty("--app-shell-navbar-width");
                            shell.style.removeProperty("--app-shell-navbar-offset");
                            shell.style.removeProperty("--app-shell-navbar-grid-width");
                        } else if (side === "right") {
                            shell.style.removeProperty("--app-shell-aside-width");
                            shell.style.removeProperty("--app-shell-aside-offset");
                            shell.style.removeProperty("--app-shell-aside-grid-width");
                        }
                    }

                    function commitSidebarWidths(lw, rw) {
                        curLeftW = lw;
                        curRightW = rw;
                        try {
                            window.localStorage.setItem("pl_sidebar_left_w", String(lw));
                            window.localStorage.setItem("pl_sidebar_right_w", String(rw));
                        } catch (_e) {}
                        if (window.dash_clientside && typeof window.dash_clientside.set_props === "function") {
                            try {
                                window.dash_clientside.set_props("sidebar-width-store", {
                                    data: { left_width: lw, right_width: rw, seq: Date.now() }
                                });
                            } catch (_err) {}
                        }
                        window.setTimeout(function () {
                            clearInlineShellVars("left");
                            clearInlineShellVars("right");
                            window.dispatchEvent(new Event("resize"));
                        }, 80);
                    }

                    // Restore custom sidebar widths once Dash finishes mounting
                    if (curLeftW !== DEFAULT_LEFT_W || curRightW !== DEFAULT_RIGHT_W) {
                        var restoreTries = 0;
                        var restoreTimer = window.setInterval(function () {
                            restoreTries += 1;
                            var shell = document.getElementById("studio-appshell");
                            if (shell && window.dash_clientside && typeof window.dash_clientside.set_props === "function") {
                                window.clearInterval(restoreTimer);
                                commitSidebarWidths(curLeftW, curRightW);
                            } else if (restoreTries > 40) {
                                window.clearInterval(restoreTimer);
                            }
                        }, 150);
                    }

                    var activeResize = null;
                    document.addEventListener("pointerdown", function (ev) {
                        var h = ev.target && ev.target.closest ? ev.target.closest(".pl-resize-handle") : null;
                        if (!h) return;
                        var side = h.id === "pl-resize-left" ? "left" : (h.id === "pl-resize-right" ? "right" : null);
                        if (!side) return;
                        ev.preventDefault();
                        var panel = h.parentElement;
                        var startW = panel ? Math.round(panel.getBoundingClientRect().width) : (side === "left" ? curLeftW : curRightW);
                        activeResize = {
                            side: side,
                            handle: h,
                            startX: ev.clientX,
                            startW: startW,
                            lastW: startW
                        };
                        h.classList.add("pl-resizing");
                        document.body.classList.add("pl-col-resizing");
                        if (h.setPointerCapture) {
                            try { h.setPointerCapture(ev.pointerId); } catch (_e) {}
                        }
                    });

                    document.addEventListener("pointermove", function (ev) {
                        if (!activeResize) return;
                        var dx = ev.clientX - activeResize.startX;
                        var minCenter = 320;
                        var vw = window.innerWidth || 1440;
                        var nextW;
                        if (activeResize.side === "left") {
                            var maxL = Math.max(220, Math.min(600, vw - curRightW - minCenter));
                            nextW = Math.max(220, Math.min(maxL, Math.round(activeResize.startW + dx)));
                        } else {
                            var maxR = Math.max(240, Math.min(640, vw - curLeftW - minCenter));
                            nextW = Math.max(240, Math.min(maxR, Math.round(activeResize.startW - dx)));
                        }
                        activeResize.lastW = nextW;
                        applyShellWidthVars(activeResize.side, nextW, true);
                    });

                    function finishResize() {
                        if (!activeResize) return;
                        var st = activeResize;
                        activeResize = null;
                        st.handle.classList.remove("pl-resizing");
                        document.body.classList.remove("pl-col-resizing");
                        var lw = st.side === "left" ? st.lastW : curLeftW;
                        var rw = st.side === "right" ? st.lastW : curRightW;
                        commitSidebarWidths(lw, rw);
                    }
                    document.addEventListener("pointerup", finishResize);
                    document.addEventListener("pointercancel", finishResize);

                    document.addEventListener("dblclick", function (ev) {
                        var h = ev.target && ev.target.closest ? ev.target.closest(".pl-resize-handle") : null;
                        if (!h) return;
                        if (h.id === "pl-resize-left") {
                            commitSidebarWidths(DEFAULT_LEFT_W, curRightW);
                        } else if (h.id === "pl-resize-right") {
                            commitSidebarWidths(curLeftW, DEFAULT_RIGHT_W);
                        }
                    });

                    // Drag-and-drop reordering in the Left Pipeline list:
                    // Always snaps to the nearest anchor slot anywhere inside the Pipeline menu (no max distance).
                    // Press Escape or drop outside the Pipeline menu to cancel cleanly.
                    var dragPipeId = null;
                    var dragPipeIdx = -1;
                    var dragCancelled = false;
                    var activeSnap = null;

                    function clearDropClasses() {
                        var els = document.querySelectorAll(".pl-pipe-drop-before, .pl-pipe-drop-after");
                        for (var i = 0; i < els.length; i++) {
                            els[i].classList.remove("pl-pipe-drop-before", "pl-pipe-drop-after");
                        }
                    }

                    function resetPipeDrag() {
                        dragPipeId = null;
                        dragPipeIdx = -1;
                        dragCancelled = false;
                        activeSnap = null;
                        clearDropClasses();
                        var dragging = document.querySelectorAll(".pl-pipe-dragging");
                        for (var i = 0; i < dragging.length; i++) {
                            dragging[i].classList.remove("pl-pipe-dragging");
                        }
                    }

                    function findNearestPipeSnap(clientY) {
                        var listEl = document.getElementById("pipeline-list-container");
                        if (!listEl) return null;
                        var items = listEl.querySelectorAll(".pl-pipe-item");
                        if (!items || !items.length) return null;

                        var bestSlot = 0;
                        var bestDist = Infinity;
                        var bestAnchor = items[0];
                        var bestAfter = false;

                        // Evaluate every insertion boundary (0 .. items.length) with no maximum distance
                        for (var i = 0; i <= items.length; i++) {
                            var boundaryY;
                            if (i === 0) {
                                boundaryY = items[0].getBoundingClientRect().top;
                            } else if (i === items.length) {
                                boundaryY = items[items.length - 1].getBoundingClientRect().bottom;
                            } else {
                                var prevR = items[i - 1].getBoundingClientRect();
                                var curR = items[i].getBoundingClientRect();
                                boundaryY = (prevR.bottom + curR.top) / 2;
                            }
                            var dist = Math.abs(clientY - boundaryY);
                            if (dist < bestDist) {
                                bestDist = dist;
                                bestSlot = i;
                                if (i < items.length) {
                                    bestAnchor = items[i];
                                    bestAfter = false;
                                } else {
                                    bestAnchor = items[items.length - 1];
                                    bestAfter = true;
                                }
                            }
                        }
                        return { insertPos: bestSlot, anchor: bestAnchor, after: bestAfter };
                    }

                    document.addEventListener("keydown", function (ev) {
                        if (dragPipeId && ev.key === "Escape") {
                            dragCancelled = true;
                            activeSnap = null;
                            clearDropClasses();
                        }
                    });

                    document.addEventListener("dragstart", function (ev) {
                        var item = ev.target && ev.target.closest ? ev.target.closest(".pl-pipe-item") : null;
                        if (!item) return;
                        var t = ev.target;
                        if (t && t.closest && t.closest("input, textarea, select, .mantine-Select-root")) {
                            ev.preventDefault();
                            return;
                        }
                        dragCancelled = false;
                        activeSnap = null;
                        dragPipeId = item.getAttribute("data-block-id");
                        dragPipeIdx = parseInt(item.getAttribute("data-block-idx") || "-1", 10);
                        item.classList.add("pl-pipe-dragging");
                        if (ev.dataTransfer) {
                            ev.dataTransfer.effectAllowed = "move";
                            try { ev.dataTransfer.setData("text/plain", dragPipeId || ""); } catch (_e) {}
                        }
                    });

                    document.addEventListener("dragover", function (ev) {
                        if (!dragPipeId) return;
                        var zone = ev.target && ev.target.closest ? ev.target.closest("#left-pipeline-dropzone") : null;
                        if (!zone || dragCancelled) {
                            activeSnap = null;
                            clearDropClasses();
                            return;
                        }
                        ev.preventDefault();
                        if (ev.dataTransfer) ev.dataTransfer.dropEffect = "move";
                        var snap = findNearestPipeSnap(ev.clientY);
                        clearDropClasses();
                        activeSnap = snap;
                        if (snap && snap.anchor) {
                            var finalIdx = dragPipeIdx < snap.insertPos ? snap.insertPos - 1 : snap.insertPos;
                            if (finalIdx !== dragPipeIdx) {
                                snap.anchor.classList.add(snap.after ? "pl-pipe-drop-after" : "pl-pipe-drop-before");
                            }
                        }
                    });

                    document.addEventListener("dragleave", function (ev) {
                        if (!dragPipeId) return;
                        var zone = document.getElementById("left-pipeline-dropzone");
                        if (zone && ev.target === zone && (!ev.relatedTarget || !zone.contains(ev.relatedTarget))) {
                            activeSnap = null;
                            clearDropClasses();
                        }
                    });

                    document.addEventListener("drop", function (ev) {
                        if (!dragPipeId) return;
                        var zone = ev.target && ev.target.closest ? ev.target.closest("#left-pipeline-dropzone") : null;
                        if (!zone || dragCancelled) {
                            resetPipeDrag();
                            return;
                        }
                        ev.preventDefault();
                        var snap = activeSnap || findNearestPipeSnap(ev.clientY);
                        var srcId = dragPipeId;
                        var srcIdx = dragPipeIdx;
                        resetPipeDrag();
                        if (!snap || srcIdx < 0) return;

                        var finalIdx = srcIdx < snap.insertPos ? snap.insertPos - 1 : snap.insertPos;
                        if (finalIdx === srcIdx) return;

                        if (window.dash_clientside && typeof window.dash_clientside.set_props === "function") {
                            try {
                                window.dash_clientside.set_props("pipeline-reorder-store", {
                                    data: { block_id: srcId, target_index: finalIdx, seq: Date.now() }
                                });
                            } catch (_err) {}
                        }
                    });

                    document.addEventListener("dragend", function () {
                        resetPipeDrag();
                    });
                })();
            </script>
        </footer>
    </body>
</html>
"""


def _connect_host(host: str) -> str:
    """Return a connectable loopback host when bound to a wildcard address."""
    return "127.0.0.1" if host in ("0.0.0.0", "::", "") else host


def _build_server_url(host: str, port: int) -> str:
    return f"http://{_connect_host(host)}:{port}"


def _pick_free_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((_connect_host(host), 0))
        return int(sock.getsockname()[1])


def _resolve_port(host: str, requested_port: int, allow_fallback: bool = False) -> int:
    if requested_port == 0:
        return _pick_free_port(host)
    if not allow_fallback:
        return requested_port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, requested_port))
            return requested_port
        except OSError:
            free_port = _pick_free_port(host)
            print(f"Port {requested_port} is busy; using free port {free_port} instead.")
            return free_port


def _wait_for_server(host: str, port: int, timeout_s: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout_s
    target_host = _connect_host(host)
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((target_host, port), timeout=0.25):
                return True
        except OSError:
            time.sleep(0.05)
    return False


def _find_chromium_binary() -> str | None:
    """Locate a Chromium-based browser executable supporting ``--app=<url>``."""
    candidates = [
        "google-chrome",
        "google-chrome-stable",
        "chromium",
        "chromium-browser",
        "microsoft-edge",
        "microsoft-edge-stable",
        "brave-browser",
        "msedge",
        "chrome",
    ]
    for name in candidates:
        found = shutil.which(name)
        if found:
            return found

    if sys.platform == "win32":
        win_roots = [
            os.environ.get("PROGRAMFILES", r"C:\Program Files"),
            os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"),
            os.environ.get("LOCALAPPDATA", ""),
        ]
        rel_paths = [
            r"Google\Chrome\Application\chrome.exe",
            r"Microsoft\Edge\Application\msedge.exe",
            r"BraveSoftware\Brave-Browser\Application\brave.exe",
            r"Chromium\Application\chrome.exe",
        ]
        for root in win_roots:
            if not root:
                continue
            for rel in rel_paths:
                candidate = Path(root) / rel
                if candidate.is_file():
                    return str(candidate)
    elif sys.platform == "darwin":
        mac_apps = [
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
            "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
            "/Applications/Chromium.app/Contents/MacOS/Chromium",
        ]
        for app_path in mac_apps:
            if Path(app_path).is_file():
                return app_path
    return None


def _open_webapp_window(url: str) -> str:
    """Open ``url`` in a frameless Chromium app window, falling back to the default browser."""
    browser = _find_chromium_binary()
    if browser is not None:
        popen_kwargs: dict[str, object] = {
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
        }
        if sys.platform != "win32":
            popen_kwargs["start_new_session"] = True
        try:
            subprocess.Popen(
                [browser, f"--app={url}", "--new-window"],
                **popen_kwargs,  # type: ignore[arg-type]
            )
            return "app"
        except OSError:
            pass
    webbrowser.open(url, new=1)
    return "browser"


def _run_webapp_mode(app: dash.Dash, host: str, port: int) -> None:
    """Run Dash server in the background and open it in dedicated browser app mode."""
    resolved_port = _resolve_port(host, port, allow_fallback=True)
    url = _build_server_url(host, resolved_port)
    server = make_server(host, resolved_port, app.server, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        if not _wait_for_server(host, resolved_port):
            raise RuntimeError(f"Timed out waiting for PulseLab Studio server at {url}.")
        launch_kind = _open_webapp_window(url)
        if launch_kind == "app":
            print(f"PulseLab Studio (App Mode) running at {url}")
        else:
            print(
                f"No Chromium/Chrome/Edge binary found; opened PulseLab Studio in default browser at {url}"
            )
        print("Press Ctrl+C to stop the server.")
        while thread.is_alive():
            thread.join(timeout=0.5)
    except KeyboardInterrupt:
        print("\nStopping PulseLab Studio...")
    finally:
        server.shutdown()
        server.server_close()


class _DesktopDownloadApi:
    """pywebview JS API bridge providing native OS Save As dialogs for all Studio downloads."""

    def __init__(self, webview_mod: Any, initial_dir: str | None = None) -> None:
        self._webview = webview_mod
        self._window: Any = None
        self._last_dir: str = str(Path(initial_dir).expanduser()) if initial_dir else str(Path.home())

    def attach_window(self, window: Any) -> None:
        self._window = window

    def save_downloaded_file(self, filename: str, content_b64: str) -> dict[str, Any]:
        if self._window is None:
            return {"saved": False, "error": "Desktop window is not ready."}
        try:
            clean_name = Path(str(filename or "pulselab_export")).name
            if not Path(self._last_dir).is_dir():
                self._last_dir = str(Path.home())
            file_dialog_enum = getattr(self._webview, "FileDialog", None)
            save_mode = getattr(file_dialog_enum, "SAVE", None) if file_dialog_enum is not None else None
            if save_mode is None:
                save_mode = getattr(self._webview, "SAVE_DIALOG", 20)
            chosen = self._window.create_file_dialog(
                save_mode,
                directory=self._last_dir,
                save_filename=clean_name,
            )
            if not chosen:
                return {"saved": False, "cancelled": True}
            target_str = chosen[0] if isinstance(chosen, (list, tuple)) else str(chosen)
            if not target_str:
                return {"saved": False, "cancelled": True}
            target = Path(target_str)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(base64.b64decode(content_b64))
            self._last_dir = str(target.parent)
            return {"saved": True, "path": str(target)}
        except Exception as exc:
            return {"saved": False, "error": str(exc)}


def _run_desktop_mode(app: dash.Dash, host: str, port: int, initial_dir: str | None = None) -> None:
    """Run Dash server in the background inside a native OS desktop window (pywebview)."""
    try:
        import webview  # type: ignore[import-not-found]
    except ImportError as exc:
        print(
            "Desktop mode requires the optional 'pywebview' dependency.\n"
            "Install it with:\n"
            '    pip install "pulselab-studio[desktop]"\n'
            "or run with '--app' instead to use a dedicated browser app window.",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc

    resolved_port = _resolve_port(host, port, allow_fallback=True)
    url = _build_server_url(host, resolved_port)
    server = make_server(host, resolved_port, app.server, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        if not _wait_for_server(host, resolved_port):
            raise RuntimeError(f"Timed out waiting for PulseLab Studio server at {url}.")
        print(f"PulseLab Studio (Desktop Window) running at {url}")
        if hasattr(webview, "settings") and isinstance(webview.settings, dict):
            webview.settings["ALLOW_DOWNLOADS"] = True
        desktop_api = _DesktopDownloadApi(webview, initial_dir=initial_dir)
        win = webview.create_window(
            "PulseLab Studio",
            url=url,
            width=1440,
            height=900,
            min_size=(960, 640),
            js_api=desktop_api,
        )
        desktop_api.attach_window(win)
        webview.start()
    finally:
        server.shutdown()
        server.server_close()


def create_app(
    default_data_dir: str | None = None,
    default_project_path: str | None = None,
    default_theme: str | None = None,
) -> dash.Dash:
    """Create and configure a PulseLab Studio Dash application instance."""
    # dash-mantine-components >= 3.0 requires React 19.2.4+ (Dash 4.x defaults to React 18).
    dash._dash_renderer._set_react_version(REQUIRED_REACT_VERSION)

    active_theme = resolve_theme(default_theme)
    app = dash.Dash(
        __name__,
        title="PulseLab Studio",
        external_stylesheets=dmc.styles.ALL,
        suppress_callback_exceptions=True,
    )
    app.index_string = _STUDIO_INDEX_STRING
    store = SessionStore(default_theme=active_theme)
    initial_session_id: str | None = None
    initial_project_path: str | None = None
    resolved_dir = default_data_dir
    if default_project_path:
        proj_path = Path(default_project_path).expanduser()
        if proj_path.exists() and proj_path.is_file():
            session = store.get_or_create("startup-project")
            load_project_file(session, proj_path)
            initial_session_id = session.session_id
            initial_project_path = session.restored_project_path
            if not resolved_dir and session.loaded_folder:
                resolved_dir = session.loaded_folder

    app.layout = build_layout(
        default_data_dir=resolved_dir,
        initial_session_id=initial_session_id,
        initial_theme=active_theme,
        initial_project_path=initial_project_path,
    )
    register_callbacks(app, store)
    return app


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``pulselab-studio``."""
    parser = argparse.ArgumentParser(
        prog="pulselab-studio",
        description="Streamlined 3-zone Plotly Dash workbench and Colab notebook generator built on pulselab.",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--app",
        action="store_true",
        help="Open Studio in a dedicated frameless browser window (Chrome/Edge/Chromium app mode; falls back to default browser).",
    )
    mode_group.add_argument(
        "--desktop",
        action="store_true",
        help="Open Studio in a native OS desktop window using pywebview (requires pip install 'pulselab-studio[desktop]').",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host address to bind (default: 127.0.0.1).")
    parser.add_argument(
        "--port",
        type=int,
        default=8050,
        help="Port to listen on (default: 8050; use 0 to pick any free port).",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Default local folder path shown in the Data Pool browser.",
    )
    parser.add_argument(
        "--project",
        default=None,
        help="Optional path to a saved .pulselab project file to open on startup.",
    )
    parser.add_argument(
        "--theme",
        default=None,
        help=f"UI theme preset ({', '.join(STUDIO_THEMES)}) or path to a custom JSON theme file (default: soft_dark).",
    )
    parser.add_argument("--debug", action="store_true", help="Enable Dash debug hot-reloading (server mode only).")
    return parser


def main(argv: list[str] | None = None) -> None:
    """Launch PulseLab Studio locally in server, dedicated web-app, or native desktop mode."""
    args = build_arg_parser().parse_args(argv)
    app = create_app(
        default_data_dir=args.data_dir,
        default_project_path=args.project,
        default_theme=args.theme,
    )

    if args.desktop:
        _run_desktop_mode(app, host=args.host, port=args.port, initial_dir=args.data_dir)
    elif args.app:
        _run_webapp_mode(app, host=args.host, port=args.port)
    else:
        resolved_port = _resolve_port(args.host, args.port, allow_fallback=False)
        app.run(host=args.host, port=resolved_port, debug=args.debug)


if __name__ == "__main__":
    main()
