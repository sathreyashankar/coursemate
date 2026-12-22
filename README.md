# 📚 CourseMate

### Your AI-Powered Learning Companion

CourseMate is an AI-powered learning assistant that uses **Retrieval-Augmented Generation (RAG)** to help students understand their course materials.

Upload a lecture PDF, ask questions, and receive contextual explanations with source and page references.

## ✨ Features

- PDF upload and text extraction.
- Intelligent text chunking and semantic search.
- AI-powered question answering using Google Gemini.
- Context-grounded explanations with page citations.
- Structured answers for easier learning.

## 🏗️ Architecture

```text
PDF Upload
    ↓
Text Extraction & Chunking
    ↓
Text Embeddings
    ↓
ChromaDB Vector Store
    ↓
Student Question
    ↓
Semantic Retrieval
    ↓
Gemini LLM
    ↓
Grounded Answer + Citations
```

## 🛠️ Tech Stack

Python · Streamlit · PyMuPDF · Sentence Transformers · ChromaDB · Google Gemini

## 🚀 Getting Started

```bash
git clone https://github.com/sathreyashankar/coursemate.git
cd coursemate

python -m venv venv
```

Activate the environment and install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file:

```env
GEMINI_API_KEY=your_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
```

Run the application:

```bash
streamlit run app/app.py
```

## 🗺️ Roadmap

- Multiple PDF support.
- Conversational learning and chat history.
- AI-generated quizzes and flashcards.
- Improved retrieval and personalised learning.

---

**Built by [S. Athreya Shankar](https://github.com/sathreyashankar)**

*Making course material easier to understand, one question at a time.*