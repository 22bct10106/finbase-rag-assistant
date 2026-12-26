# FinBase AI Customer Support Assistant

A RAG (Retrieval-Augmented Generation) customer support chatbot built with **FastAPI**, **ChromaDB**, and **Google Gemini API**. It answers questions strictly from provided policy PDFs, cites exact source documents and page numbers, maintains conversation memory for follow-ups, and safely refuses out-of-scope queries.

## Features
- **Grounded RAG Pipeline:** Retrieves relevant document chunks from ChromaDB using `gemini-embedding-001` and generates answers with `gemini-3.5-flash-lite`.
- **Source Citations:** Displays exact source PDF names and page numbers for factual answers.
- **Conversation Memory:** Remembers recent turns per session to handle follow-ups (e.g., *"Summarize that in 2 bullet points"*).
- **Safe Out-of-Scope Refusal:** Refuses unrelated questions instead of hallucinating, and clears citations on refusals.
- **Markdown Rendering:** Clean frontend chat UI using `marked.js`.

## Tech Stack
- **Backend:** FastAPI, Python, ChromaDB, Google GenAI SDK (`google-genai`)
- **Frontend:** HTML, CSS, JavaScript (`marked.js`)

## Setup & Run Locally
1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Set environment variable:** Create a `.env` file with:
   ```env
   GEMINI_API_KEY=your_api_key_here
   ```
3. **Ingest documents:** Run `python ingest.py` to populate `chroma_db/`.
4. **Start the server:**
   ```bash
   uvicorn main:app --reload
   ```
5. **Open the UI:** Open `index.html` in your browser.
