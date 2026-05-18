# LogicHover ✨

**LogicHover** is an intelligent, context-aware Chrome Extension that acts as your personal AI reading and coding assistant. By simply selecting text on any webpage, LogicHover provides real-time, streaming AI explanations, simplifications, and contextual analysis powered by Google's Gemma models.

Designed with distinct profiles for **Students**, **Researchers**, and **Developers**, it dynamically adjusts its explanation depth and features to suit your needs.

---

## 🌟 Key Features

*   **⚡ Real-Time True Streaming:** Responses are streamed chunk-by-chunk using Server-Sent Events (SSE) for a blazing-fast, live typing experience.
*   **🧑‍🎓 Tailored User Profiles:**
    *   **Student Mode:** Get simple analogies, ELI5 explanations, flashcards, and mnemonics.
    *   **Researcher Mode:** Compare different texts, generate literature reviews from highlights, and analyze academic citations.
    *   **Developer Mode:** Enhance code readability, analyze architecture, and get technical breakdowns of selected snippets.
*   **🧠 Session Memory & Highlights:** Save important highlights and maintain conversation context across your reading sessions.
*   **🛡️ Secure & Sandboxed:** Uses DOMPurify to securely render Markdown and code blocks without XSS vulnerabilities.

---

## 🛠️ Architecture & Tech Stack

LogicHover is divided into two main components:

1.  **Frontend (Chrome Extension):**
    *   Vanilla JavaScript, HTML5, CSS3
    *   [Marked.js](https://marked.js.org/) for Markdown parsing
    *   [DOMPurify](https://github.com/cure53/DOMPurify) for security
2.  **Backend (Python API):**
    *   [FastAPI](https://fastapi.tiangolo.com/) for the high-performance async REST API
    *   [LangChain](https://www.langchain.com/) for prompt orchestration and chaining
    *   [Google Generative AI SDK](https://ai.google.dev/) (Powered by Gemma-4-31b-it)

---

## 🚀 Getting Started

### Prerequisites
*   Python 3.9+
*   Google Chrome browser
*   Gemini API Key (from Google AI Studio)

### 1. Backend Setup

1.  Navigate to the backend directory:
    ```bash
    cd backend
    ```
2.  Create a virtual environment and activate it:
    ```bash
    python -m venv venv
    # Windows
    venv\Scripts\activate
    # macOS/Linux
    source venv/bin/activate
    ```
3.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
    *(Note: Ensure you have `fastapi`, `uvicorn`, `langchain`, `langchain-google-genai`, and `google-generativeai` installed).*

4.  Set up your environment variables by creating a `.env` file in the `backend` folder:
    ```env
    GEMINI_API_KEY=your_google_api_key_here
    MODEL_NAME=gemma-4-31b-it
    ```

5.  Run the FastAPI server:
    ```bash
    python main.py
    # The server will start on http://localhost:8000
    ```

### 2. Extension Setup (Frontend)

1.  Open Google Chrome and go to `chrome://extensions/`.
2.  Enable **"Developer mode"** in the top right corner.
3.  Click on **"Load unpacked"**.
4.  Select the `extension` folder inside the `LogicHover` directory.
5.  Pin the LogicHover extension to your browser toolbar.

---

## 🎮 How to Use

1.  Click the LogicHover extension icon to open the **Settings** page and select your Role (Student/Researcher/Developer) and Level (Beginner/Intermediate/Advanced).
2.  Go to any webpage or article.
3.  Highlight any text, code, or paragraph.
4.  A floating toolbar will appear next to your cursor.
5.  Click an action (e.g., *Explain*, *Enhance*, *Compare*) and watch the AI stream its analysis instantly!

---

## 📝 License

This project is open-source and released under the **Kaggle License**. Feel free to use, modify, and distribute the code in accordance with the license terms.
