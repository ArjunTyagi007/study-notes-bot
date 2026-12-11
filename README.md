# 📚 PDF Study Notes Q&A Bot with Token Governance

A Streamlit app that lets students chat with their own PDF study notes using
Google Gemini (`gemini-2.5-flash`), while tracking every token spent.

## ✨ Features
- Upload a PDF and ask questions in a chat interface
- Answers are grounded strictly in the uploaded notes (no outside facts)
- Per-answer token breakdown (input / output / total)
- Cumulative session counter and progress bar against a configurable budget
- Friendly handling of scanned PDFs, missing API keys, and API errors

## 🧠 What this project demonstrates

### Generative AI
- Uses the official `google-genai` SDK to call a hosted LLM
- Sends multi-turn chat history so follow-up questions work
- Handles real-world failures (invalid key, quota limits, blocked responses)

### Prompt Engineering
- A role-based system prompt ("encouraging University Teaching Assistant")
- **Strict grounding** with a fixed refusal phrase, which reduces hallucination
- Notes are wrapped in `<notes>` tags, and the model is told to treat them as data, not instructions
- Output-format rules (bullets, simple language, code blocks)
- Low temperature (0.2) for factual answers

### Token Governance
- Reads `response.usage_metadata` (prompt, candidates, total tokens) from every call
- Shows usage under each answer and as a running session total
- Enforces a session budget: warns at 80% and blocks new questions at 100%
- Limits cost via a PDF character cap and a sliding window of chat history

## 🚀 Quick start
    python -m venv venv && source venv/bin/activate
    pip install -r requirements.txt
    export GEMINI_API_KEY="your-key"
    streamlit run app.py

Get a free API key at https://aistudio.google.com/apikey

## 🗂️ Project structure
    app.py              # Entire application (UI, PDF parsing, LLM call, token tracking)
    requirements.txt    # Dependencies

## ⚠️ Limitations
- Scanned/image-only PDFs need OCR first
- Very long PDFs are truncated to 400,000 characters
- Token counts reset when the browser session ends

## 🔮 Ideas for extension
- Add retrieval (embeddings and chunking) for very large documents
- Log usage to a CSV or database for cross-session governance
- Add per-request cost estimates
