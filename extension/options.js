const PREVIEWS = {
    student: {
        beginner: "Simple analogy-focused explanations. I will avoid jargon and make everything easy to understand.",
        intermediate: "Clear structured explanations for students with some background knowledge.",
        advanced: "Detailed conceptual breakdowns suitable for university-level understanding."
    },
    researcher: {
        beginner: "Accessible summaries of research findings without complex methodology.",
        intermediate: "Standard academic analysis including methods and limitations.",
        advanced: "Rigorous academic analysis with methodological nuance and critical evaluation."
    },
    developer: {
        beginner: "Code explanations focused on what the code does and how to use it.",
        intermediate: "Technical breakdown including architecture, performance, and best practices.",
        advanced: "Expert-level analysis of implementation details, edge cases, and systemic impact."
    }
};

document.addEventListener("DOMContentLoaded", () => {
    // Load saved settings
    chrome.storage.local.get(["lh_user_type", "lh_user_level"], (res) => {
        const type = res.lh_user_type || "student";
        const level = res.lh_user_level || "beginner";
        
        const typeRadio = document.querySelector(`input[name="userType"][value="${type}"]`);
        if (typeRadio) typeRadio.checked = true;
        
        const levelRadio = document.querySelector(`input[name="userLevel"][value="${level}"]`);
        if (levelRadio) levelRadio.checked = true;
        
        updatePreview(type, level);
    });

    // Listen for changes
    document.querySelectorAll('input[name="userType"]').forEach(radio => {
        radio.addEventListener("change", (e) => {
            const type = e.target.value;
            chrome.storage.local.set({ lh_user_type: type });
            updatePreview(type, getSelectedLevel());
            showToast();
        });
    });

    document.querySelectorAll('input[name="userLevel"]').forEach(radio => {
        radio.addEventListener("change", (e) => {
            const level = e.target.value;
            chrome.storage.local.set({ lh_user_level: level });
            updatePreview(getSelectedType(), level);
            showToast();
        });
    });
});

function getSelectedType() {
    return document.querySelector('input[name="userType"]:checked')?.value || "student";
}

function getSelectedLevel() {
    return document.querySelector('input[name="userLevel"]:checked')?.value || "beginner";
}

function updatePreview(type, level) {
    const previewEl = document.getElementById("preview-text");
    previewEl.textContent = `"${PREVIEWS[type][level]}"`;
}

let toastTimeout;
function showToast() {
    const toast = document.getElementById("toast");
    toast.classList.add("show");
    clearTimeout(toastTimeout);
    toastTimeout = setTimeout(() => {
        toast.classList.remove("show");
    }, 2000);
}
