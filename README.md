# 🤖 Simple RAG Chatbot

A minimal Retrieval-Augmented Generation (RAG) chatbot built with Python, Sentence Transformers, and Claude (Anthropic).

## 📌 What is RAG?

RAG = **Retrieve** relevant documents → **Augment** the prompt → **Generate** an answer with an LLM.

## 🗂️ Project Structure

```
simple-rag/
├── rag.py              # Main RAG pipeline
├── knowledge_base.txt  # Your custom knowledge base
├── requirements.txt    # Python dependencies
└── README.md
```

## ⚙️ Setup & Run

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/simple-rag.git
cd simple-rag

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set your Anthropic API key
export ANTHROPIC_API_KEY=your_api_key_here   # Mac/Linux
set ANTHROPIC_API_KEY=your_api_key_here      # Windows

# 5. Run the chatbot
python rag.py
```

## 💬 Example

```
You: What is RAG?
📄 Retrieved Context:
  1. RAG stands for Retrieval-Augmented Generation...
  2. In RAG, relevant documents are first retrieved...

🤖 Claude's Answer:
RAG (Retrieval-Augmented Generation) is a technique that combines...
```

## 🔧 Customization

Edit `knowledge_base.txt` to add your own content — one fact or sentence per line.

## 📦 Tech Stack

| Tool | Purpose |
|------|---------|
| `sentence-transformers` | Text embeddings |
| `numpy` | Cosine similarity search |
| `anthropic` | LLM generation via Claude |
