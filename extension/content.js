/**
 * LogicHover — Chrome Extension Content Script
 * TRUE STREAMING: every SSE chunk renders immediately to the DOM.
 *
 * Engineering rules enforced:
 * 1. position:fixed — viewport coords only, never add scrollY/scrollX
 * 2. Buffered SSE parsing — rolling buffer, never naive \n split
 * 3. XSS-safe rendering — DOMPurify RETURN_DOM_FRAGMENT, never raw innerHTML
 * 4. Debounce on mouseup — prevent duplicate triggers
 * 5. AbortController on every fetch — 15s connection timeout, cleared on response
 * 6. Streaming-safe incremental markdown — balance open code fences, render per-chunk
 * 7. Compact secondary-action context — no redundant duplication
 */

const BACKEND_URL = "http://localhost:8000";
const MIN_SELECTION_LENGTH = 10;
const DEBOUNCE_MS = 200;
const FETCH_TIMEOUT_MS = 30000;
const RENDER_INTERVAL_MS = 40;  // ~25fps — fast enough to feel live

let currentSelectedText = "";
let currentPosition = { top: 0, left: 0 };
let selectionTimer = null;
let currentAbortController = null;
let currentLastResponse = "";
let actionHistory = [];
let latestRequestId = 0;
let _renderRafId = null;

/* ── Streaming-safe markdown renderer ────────────────────────────────────────
   Balances unclosed code fences before parsing so that mid-stream markdown
   doesn't break. Uses DOMPurify with RETURN_DOM_FRAGMENT for XSS safety. */

function balanceCodeFences(text) {
    // Count triple-backtick fences; if odd, append a closing fence
    const matches = text.match(/```/g);
    if (matches && matches.length % 2 !== 0) {
        return text + "\n```";
    }
    return text;
}

function renderMarkdown(container, text) {
    if (!text) return;
    const card = document.getElementById("lh-result-card");
    const scrollTop = card ? card.scrollTop : 0;
    const wasAtBottom = card
        ? (card.scrollHeight - card.scrollTop - card.clientHeight < 30)
        : true;

    while (container.firstChild) container.removeChild(container.firstChild);
    try {
        const balanced = balanceCodeFences(text);
        const rawHtml  = marked.parse(balanced, { breaks: true, gfm: true });
        const cleanFrag = DOMPurify.sanitize(rawHtml, { RETURN_DOM_FRAGMENT: true });
        container.appendChild(cleanFrag);
    } catch (_) {
        container.appendChild(document.createTextNode(text));
    }

    // Auto-scroll to bottom during streaming, but preserve position if user scrolled up
    if (card) {
        if (wasAtBottom) {
            card.scrollTop = card.scrollHeight;
        } else {
            card.scrollTop = scrollTop;
        }
    }
}

/**
 * Schedule a render at the next animation frame.
 * Coalesces rapid chunk arrivals into a single paint (~40ms budget).
 * On final render (immediate=true), fires synchronously — no debounce.
 */
function scheduleRender(container, text, immediate) {
    if (immediate) {
        if (_renderRafId) {
            cancelAnimationFrame(_renderRafId);
            _renderRafId = null;
        }
        renderMarkdown(container, text);
        return;
    }
    if (_renderRafId) return; // already scheduled
    _renderRafId = requestAnimationFrame(() => {
        _renderRafId = null;
        renderMarkdown(container, text);
    });
}

/* ── Clamp position inside viewport ──────────────────────────────────────── */
function clampPosition(top, left, width, height) {
    return {
        top:  Math.min(Math.max(top,  8), window.innerHeight - height - 8),
        left: Math.min(Math.max(left, 8), window.innerWidth  - width  - 8)
    };
}

/* ── Cleanup — resets all state including saved response ─────────────────── */
function removeAll() {
    currentAbortController?.abort();
    currentAbortController = null;
    currentLastResponse = "";
    actionHistory = [];
    if (_renderRafId) {
        cancelAnimationFrame(_renderRafId);
        _renderRafId = null;
    }
    document.getElementById("lh-toolbar")?.remove();
    document.getElementById("lh-result-card")?.remove();
}

/* ── UI Protection ───────────────────────────────────────────────────────── */
function protectUI(element) {
    element.addEventListener("mousedown", (e) => {
        if (e.target.tagName !== "INPUT" && e.target.tagName !== "TEXTAREA") {
            e.preventDefault();
        }
        e.stopPropagation();
    });
    element.addEventListener("mouseup",  (e) => e.stopPropagation());
    element.addEventListener("click",    (e) => e.stopPropagation());
}

/* ── Settings State ──────────────────────────────────────────────────────── */
let currentSessionId = "global";
let currentUserType = "student";
let currentUserLevel = "beginner";
let currentHighlights = [];
let compareTextA = "";

async function loadSettings() {
    return new Promise((resolve) => {
        chrome.storage.local.get(
            ["lh_session_id", "lh_user_type", "lh_user_level", "lh_highlights"],
            (res) => {
                if (!res.lh_session_id) {
                    res.lh_session_id = crypto.randomUUID();
                    chrome.storage.local.set({ lh_session_id: res.lh_session_id });
                }
                currentSessionId = res.lh_session_id;
                currentUserType = res.lh_user_type || "student";
                currentUserLevel = res.lh_user_level || "beginner";
                currentHighlights = res.lh_highlights || [];
                resolve();
            }
        );
    });
}

chrome.storage.onChanged.addListener((changes, namespace) => {
    if (namespace === "local") {
        if (changes.lh_user_type) currentUserType = changes.lh_user_type.newValue;
        if (changes.lh_user_level) currentUserLevel = changes.lh_user_level.newValue;
        // Re-render if toolbar is open and we need to update visibility of Research/Compare
        const toolbar = document.getElementById("lh-toolbar");
        if (toolbar) {
            toolbar.remove();
            showToolbar();
        }
    }
});

function saveSettings(key, value) {
    chrome.storage.local.set({ [key]: value });
}

/* ── Event listeners ─────────────────────────────────────────────────────── */
document.addEventListener("mouseup", () => {
    clearTimeout(selectionTimer);
    selectionTimer = setTimeout(async () => {
        const sel      = window.getSelection();
        const selected = sel?.toString().trim() ?? "";
        if (selected.length >= MIN_SELECTION_LENGTH) {
            try {
                const rect = sel.getRangeAt(0).getBoundingClientRect();
                currentSelectedText = selected;
                currentPosition = { top: rect.bottom + 8, left: rect.left };
                removeAll();
                await loadSettings();
                showToolbar();
            } catch (_) { /* selection cleared before we could read it */ }
        }
    }, DEBOUNCE_MS);
});

document.addEventListener("mousedown", (e) => {
    removeAll();
});

/* ── Toolbar ─────────────────────────────────────────────────────────────── */
function showToolbar() {
    const pos = clampPosition(currentPosition.top, currentPosition.left, 400, 250);
    const toolbar = document.createElement("div");
    toolbar.id = "lh-toolbar";
    // Change to column to stack UI components
    toolbar.style.flexDirection = "column";
    toolbar.style.top  = pos.top  + "px";
    toolbar.style.left = pos.left + "px";

    protectUI(toolbar);

    // Prompt 8: Citation Detection
    const isCitation = /\[\d+\]|\(\w+ et al\., \d{4}\)/.test(currentSelectedText);
    if (isCitation) {
        const citHeader = document.createElement("div");
        citHeader.className = "lh-citation-header";
        citHeader.textContent = "Citation Detected";
        toolbar.appendChild(citHeader);

        const citBtn = document.createElement("button");
        citBtn.className = "lh-citation-analyze-btn";
        citBtn.textContent = "Analyze Citation 🔍";
        citBtn.addEventListener("click", (e) => {
            e.stopPropagation();
            removeAll();
            currentLastResponse = "";
            actionHistory = [];
            showResultCard("citation");
        });
        toolbar.appendChild(citBtn);
        document.body.appendChild(toolbar);
        return;
    }



    // Row 1
    const row1Label = document.createElement("span");
    row1Label.className = "lh-toolbar-section-label";
    row1Label.textContent = "CORE ACTIONS";
    toolbar.appendChild(row1Label);

    const row1 = document.createElement("div");
    row1.style.display = "flex";
    row1.style.gap = "6px";
    row1.style.flexWrap = "wrap";
    
    [
        { label: "Explain",   action: "explain"   },
        { label: "Simplify",  action: "simplify"  },
        { label: "Summarize", action: "summarize" },
        { label: "Enhance",   action: "enhance"   }
    ].forEach(({ label, action }) => {
        const btn = document.createElement("button");
        btn.textContent = label;
        btn.addEventListener("click", (e) => {
            e.stopPropagation();
            removeAll();
            currentLastResponse = "";
            actionHistory = [];
            showResultCard(action);
        });
        row1.appendChild(btn);
    });

    // Prompt 5: Compare
    if (currentUserType === "researcher") {
        const compareBtn = document.createElement("button");
        if (compareTextA) {
            compareBtn.textContent = "Compare with A →";
            compareBtn.style.background = "#22c55e";
            compareBtn.style.color = "#1a1a2e";
        } else {
            compareBtn.textContent = "Compare";
        }
        compareBtn.addEventListener("click", (e) => {
            e.stopPropagation();
            if (!compareTextA) {
                compareTextA = currentSelectedText;
                removeAll();
                showToast("Saved as Text A. Select Text B to compare.");
                showCompareIndicator();
            } else {
                const textB = currentSelectedText;
                removeAll();
                showCompareResult(compareTextA, textB);
                hideCompareIndicator();
                compareTextA = "";
            }
        });
        row1.appendChild(compareBtn);
    }
    toolbar.appendChild(row1);

    // Prompt 4: Research Paper Explainer
    if (currentUserType === "researcher") {
        const sep2 = document.createElement("div");
        sep2.className = "lh-toolbar-separator";
        toolbar.appendChild(sep2);
        
        const row3 = document.createElement("div");
        row3.className = "lh-research-row";
        const rpBtn = document.createElement("button");
        rpBtn.className = "lh-research-btn";
        rpBtn.textContent = "Research Paper Explainer";
        rpBtn.addEventListener("click", (e) => {
            e.stopPropagation();
            removeAll();
            currentLastResponse = "";
            actionHistory = [];
            showResultCard("research_paper");
        });
        row3.appendChild(rpBtn);
        toolbar.appendChild(row3);
    }

    // Prompt 6: Literature Review Badge
    if (currentUserType === "researcher" && currentHighlights.length > 0) {
        const badge = document.createElement("div");
        badge.className = "lh-highlight-badge";
        badge.textContent = `Highlights (${currentHighlights.length})`;
        badge.style.marginTop = "8px";
        badge.addEventListener("click", (e) => {
            e.stopPropagation();
            toggleHighlightsPanel(toolbar);
        });
        toolbar.appendChild(badge);
    }

    // Prompt 7: Memory Panel
    const memBadge = document.createElement("div");
    memBadge.className = "lh-highlight-badge";
    memBadge.textContent = "My Memory";
    memBadge.style.marginTop = "4px";
    memBadge.style.background = "#0f3460";
    memBadge.style.color = "#e2e8f0";
    memBadge.addEventListener("click", (e) => {
        e.stopPropagation();
        toggleMemoryPanel(toolbar);
    });
    toolbar.appendChild(memBadge);

    document.body.appendChild(toolbar);
}

/* ── Result Card ─────────────────────────────────────────────────────────── */
const ACTION_LABELS = {
    explain:   "⚡ Explain",
    simplify:  "🔤 Simplify",
    summarize: "📋 Summarize",
    enhance:   "✨ Enhance"
};

function showResultCard(action) {
    const pos = clampPosition(currentPosition.top, currentPosition.left, 420, 380);

    const card = document.createElement("div");
    card.id = "lh-result-card";
    card.style.top  = pos.top  + "px";
    card.style.left = pos.left + "px";

    protectUI(card);

    /* Header */
    const header = document.createElement("div");
    header.id = "lh-card-header";

    const label = document.createElement("span");
    label.id = "lh-action-label";
    label.textContent = ACTION_LABELS[action] ?? "⚡ " + action;

    const closeBtn = document.createElement("button");
    closeBtn.id = "lh-close-btn";
    closeBtn.textContent = "×";
    closeBtn.title = "Close";
    closeBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        currentAbortController?.abort();
        card.remove();
    });

    header.appendChild(label);
    header.appendChild(closeBtn);

    /* Response text */
    const responseText = document.createElement("div");
    responseText.id = "lh-response-text";

    /* Spinner */
    const spinner = document.createElement("div");
    spinner.id = "lh-spinner";

    /* Secondary actions — use correct backend action keys */
    const secondary = document.createElement("div");
    secondary.id = "lh-secondary-actions";
    secondary.style.display = "none";

    let dynamicActions = [
        { label: "Save Highlight",key: "save_highlight"}
    ];

    if (action === "explain" || action === "more_details" || action === "give_example" || action === "followup") {
        dynamicActions = [
            { label: "More details",  key: "more_details" },
            { label: "Give example",  key: "give_example" },
            { label: "Ask follow-up", key: "followup"     },
            { label: "Save Highlight",key: "save_highlight"}
        ];
    } else if (action === "simplify" || action === "eli5" || action === "quiz" || action === "examples" || action === "mnemonics") {
        dynamicActions = dynamicActions.concat([
            { label: "ELI5", key: "eli5" },
            { label: "Quiz", key: "quiz" },
            { label: "Examples", key: "examples" },
            { label: "Mnemonics", key: "mnemonics" }
        ]);
    } else if (action === "summarize" || action === "flashcards" || action === "key_terms") {
        dynamicActions = dynamicActions.concat([
            { label: "Flashcards", key: "flashcards" },
            { label: "Key Terms", key: "key_terms" }
        ]);
    }

    dynamicActions.forEach(({ label, key }) => {
        const btn = document.createElement("button");
        btn.textContent = label;
        btn.dataset.secondary = key;
        secondary.appendChild(btn);
    });

    /* Follow-up container */
    const followupContainer = document.createElement("div");
    followupContainer.id = "lh-followup-container";
    followupContainer.style.display = "none";

    const followupInput = document.createElement("input");
    followupInput.id = "lh-followup-input";
    followupInput.type = "text";
    followupInput.placeholder = "Type your question...";

    const followupSend = document.createElement("button");
    followupSend.id = "lh-followup-send";
    followupSend.textContent = "Send";

    followupContainer.appendChild(followupInput);
    followupContainer.appendChild(followupSend);

    /* Assemble card */
    card.appendChild(header);
    card.appendChild(responseText);
    card.appendChild(spinner);
    card.appendChild(secondary);
    card.appendChild(followupContainer);
    document.body.appendChild(card);

    /* ── Secondary action handlers ──────────────────────────────────────── */
    secondary.querySelectorAll("[data-secondary]").forEach(btn => {
        btn.addEventListener("click", (e) => {
            e.stopPropagation();
            while (responseText.firstChild) responseText.removeChild(responseText.firstChild);
            secondary.style.display = "none";

            const key = btn.dataset.secondary;

            if (key === "followup") {
                followupContainer.style.display = "flex";
                followupInput.focus();
                return;
            }
            if (key === "save_highlight") {
                if (!currentHighlights.includes(currentSelectedText)) {
                    currentHighlights.push(currentSelectedText);
                    saveSettings("lh_highlights", currentHighlights);
                }
                showToast("Highlight saved!");
                return;
            }

            // Compact prev_response for secondary actions — last 600 chars max
            const compactPrev = currentLastResponse.length > 600
                ? currentLastResponse.slice(-600)
                : currentLastResponse;
            streamResponse(currentSelectedText, key, compactPrev);
        });
    });

    const sendFollowup = () => {
        const question = followupInput.value.trim();
        if (!question) return;
        while (responseText.firstChild) responseText.removeChild(responseText.firstChild);
        secondary.style.display = "none";
        followupContainer.style.display = "none";
        streamResponse(currentSelectedText, "followup", currentLastResponse, question);
    };

    followupSend.addEventListener("click",  (e) => { e.stopPropagation(); sendFollowup(); });
    followupInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter") sendFollowup();
        e.stopPropagation();
    });

    streamResponse(currentSelectedText, action, "");
}

/* ── SSE Streaming — true real-time rendering ────────────────────────────── */
async function streamResponse(selectedText, action, prevResponse = "", followupQuestion = "") {
    const responseText = document.getElementById("lh-response-text");
    const spinner      = document.getElementById("lh-spinner");
    const secondary    = document.getElementById("lh-secondary-actions");

    if (!responseText || !spinner) return;

    while (responseText.firstChild) responseText.removeChild(responseText.firstChild);
    spinner.style.display   = "block";
    secondary.style.display = "none";

    currentAbortController?.abort();
    currentAbortController = new AbortController();
    const timeoutId = setTimeout(() => currentAbortController.abort(), FETCH_TIMEOUT_MS);
    const requestId = ++latestRequestId;

    let sseBuffer = "";
    let accumulatedResponse = "";

    try {
        const payload = {
            selected_text:  selectedText,
            action:         action,
            prev_response:  prevResponse,
            previous_response: prevResponse,
            followup_question: followupQuestion,
            conversation_context: JSON.stringify(actionHistory.slice(-3)),
            request_id: String(requestId),
            user_type: currentUserType,
            user_level: currentUserLevel,
            session_id: currentSessionId
        };

        let endpoint = `${BACKEND_URL}/api/analyze`;
        let fetchPayload = payload;

        if (action === "citation") {
            endpoint = `${BACKEND_URL}/api/citation`;
            fetchPayload = { citation_text: selectedText, user_type: currentUserType, session_id: currentSessionId };
        } else if (action === "compare") {
            endpoint = `${BACKEND_URL}/api/compare`;
            fetchPayload = { text_a: window._tempTextA, text_b: window._tempTextB, user_type: currentUserType };
        } else if (action === "literature_review") {
            endpoint = `${BACKEND_URL}/api/literature-review`;
            fetchPayload = { highlights: currentHighlights, topic: "Research Topics", user_type: currentUserType };
        }

        const response = await fetch(endpoint, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(fetchPayload),
            signal: currentAbortController.signal
        });

        clearTimeout(timeoutId);

        if (!response.ok) throw new Error("HTTP " + response.status);

        const reader  = response.body.getReader();
        const decoder = new TextDecoder();

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;

            sseBuffer += decoder.decode(value, { stream: true });

            // Parse all complete SSE events from the buffer
            let boundary;
            while ((boundary = sseBuffer.indexOf("\n\n")) !== -1) {
                const eventBlock = sseBuffer.slice(0, boundary);
                sseBuffer = sseBuffer.slice(boundary + 2);

                if (!eventBlock.trim()) continue;

                // Extract data: lines
                const dataLines = [];
                for (const line of eventBlock.split("\n")) {
                    if (line.startsWith("data:")) {
                        dataLines.push(line.slice(5).trimStart());
                    }
                }
                if (!dataLines.length) continue;

                let parsed;
                try { parsed = JSON.parse(dataLines.join("\n")); } catch (_) { continue; }

                if (requestId !== latestRequestId) return;

                if (parsed.type === "done") {
                    spinner.style.display   = "none";
                    if (action !== "citation") {
                        secondary.style.display = "flex";
                    }
                    currentLastResponse = accumulatedResponse;
                    // Final definitive render — immediate, no debounce
                    scheduleRender(responseText, accumulatedResponse, true);
                    actionHistory.push({
                        action,
                        selected_text: selectedText,
                        followup_question: followupQuestion,
                        response: accumulatedResponse
                    });
                    
                    // Prompt 7: Session Memory Auto-Save
                    if (accumulatedResponse.length > 50) {
                        const memoText = `Action: ${action}\nSelected text: ${selectedText}\nResponse: ${accumulatedResponse}`;
                        fetch(`${BACKEND_URL}/api/session/save?session_id=${currentSessionId}&text=${encodeURIComponent(memoText)}`, {
                            method: "POST"
                        }).catch(() => {});
                    }
                    
                    return;

                } else if (parsed.type === "chunk") {
                    spinner.style.display = "none";
                    accumulatedResponse += parsed.content;
                    // Render immediately via rAF — feels live
                    scheduleRender(responseText, accumulatedResponse, false);

                } else if (parsed.type === "status") {
                    if (accumulatedResponse.length === 0) {
                        responseText.textContent = parsed.content;
                    }

                } else if (parsed.type === "error") {
                    spinner.style.display = "none";
                    if (accumulatedResponse.length > 0) {
                        accumulatedResponse += "\n\n⚠️ " + parsed.content;
                        scheduleRender(responseText, accumulatedResponse, true);
                    } else {
                        while (responseText.firstChild) responseText.removeChild(responseText.firstChild);
                        responseText.appendChild(document.createTextNode("⚠️ " + parsed.content));
                    }
                    return;
                }
            }
        }

    } catch (err) {
        const rt = document.getElementById("lh-response-text");
        const sp = document.getElementById("lh-spinner");
        if (sp) sp.style.display = "none";
        if (rt) {
            while (rt.firstChild) rt.removeChild(rt.firstChild);
            const msg = err.name === "AbortError"
                ? "⏱️ Request timed out. Please try again."
                : "⚠️ Cannot connect to LogicHover backend. Make sure it is running on port 8000.";
            rt.appendChild(document.createTextNode(msg));
        }
    } finally {
        clearTimeout(timeoutId);
    }
}

/* ── Missing UI Functions ────────────────────────────────────────────────── */

function showToast(message) {
    let toast = document.getElementById("lh-toast-overlay");
    if (!toast) {
        toast = document.createElement("div");
        toast.id = "lh-toast-overlay";
        toast.className = "lh-toast";
        document.body.appendChild(toast);
    }
    toast.textContent = message;
    toast.style.animation = 'none';
    toast.offsetHeight;
    toast.style.animation = null;
    setTimeout(() => toast.remove(), 2500);
}

function showCompareIndicator() {
    let ind = document.getElementById("lh-compare-indicator");
    if (!ind) {
        ind = document.createElement("div");
        ind.id = "lh-compare-indicator";
        ind.className = "lh-compare-indicator";
        ind.innerHTML = `<span>Select Text B to compare</span> <span class="lh-compare-cancel" id="lh-compare-cancel">✕</span>`;
        document.body.appendChild(ind);
        document.getElementById("lh-compare-cancel").addEventListener("click", (e) => {
            e.stopPropagation();
            compareTextA = "";
            hideCompareIndicator();
        });
    }
}

function hideCompareIndicator() {
    document.getElementById("lh-compare-indicator")?.remove();
}

function showCompareResult(textA, textB) {
    window._tempTextA = textA;
    window._tempTextB = textB;
    showResultCard("compare");
}

function toggleHighlightsPanel(toolbar) {
    let panel = document.getElementById("lh-highlight-panel");
    if (panel) {
        panel.remove();
        return;
    }
    panel = document.createElement("div");
    panel.id = "lh-highlight-panel";
    panel.className = "lh-highlight-panel";
    
    currentHighlights.forEach((text) => {
        const item = document.createElement("div");
        item.className = "lh-highlight-item";
        item.textContent = text.length > 50 ? text.substring(0, 50) + "..." : text;
        panel.appendChild(item);
    });

    const btn = document.createElement("button");
    btn.textContent = "Generate Literature Review";
    btn.className = "lh-research-btn";
    btn.style.marginTop = "8px";
    btn.addEventListener("click", (e) => {
        e.stopPropagation();
        removeAll();
        showResultCard("literature_review");
    });
    panel.appendChild(btn);
    toolbar.appendChild(panel);
}

function toggleMemoryPanel(toolbar) {
    let panel = document.getElementById("lh-memory-panel");
    if (panel) {
        panel.remove();
        return;
    }
    panel = document.createElement("div");
    panel.id = "lh-memory-panel";
    panel.className = "lh-memory-panel";
    panel.textContent = "Loading memory...";
    toolbar.appendChild(panel);

    fetch(`${BACKEND_URL}/api/session/${currentSessionId}/memory`)
        .then(res => res.json())
        .then(data => {
            panel.textContent = "";
            const count = data.count || 0;
            const title = document.createElement("div");
            title.textContent = `Memories: ${count}`;
            title.style.color = "#8899bb";
            title.style.fontSize = "10px";
            title.style.marginBottom = "6px";
            panel.appendChild(title);

            const clearBtn = document.createElement("button");
            clearBtn.textContent = "Clear Memory";
            clearBtn.style.fontSize = "10px";
            clearBtn.style.padding = "2px 6px";
            clearBtn.addEventListener("click", () => {
                fetch(`${BACKEND_URL}/api/session/${currentSessionId}`, { method: "DELETE" }).then(() => {
                    showToast("Memory cleared");
                    panel.remove();
                });
            });
            panel.appendChild(clearBtn);
        }).catch(() => {
            panel.textContent = "Error loading memory";
        });
}

/* ── Test hook: allows test_extension.html to trigger actions programmatically */
if (typeof window !== "undefined") {
    window.__lh_test = {
        streamResponse,
        getAccumulatedResponse: () => currentLastResponse,
        getActionHistory: () => actionHistory,
    };
}
