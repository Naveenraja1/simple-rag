"""
Simple RAG (Retrieval-Augmented Generation) Project
Uses: sentence-transformers + numpy + anthropic
"""

import os
import numpy as np
from sentence_transformers import SentenceTransformer
import anthropic

# ─────────────────────────────────────────
# 1. LOAD KNOWLEDGE BASE
# ─────────────────────────────────────────
def load_knowledge_base(filepath: str) -> list[str]:
    """Load and split the knowledge base into chunks."""
    with open(filepath, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]
    return lines


# ─────────────────────────────────────────
# 2. BUILD VECTOR STORE
# ─────────────────────────────────────────
def build_vector_store(chunks: list[str], model: SentenceTransformer) -> np.ndarray:
    """Convert text chunks into embeddings."""
    print("🔄 Building vector store...")
    embeddings = model.encode(chunks, normalize_embeddings=True)
    print(f"✅ Indexed {len(chunks)} chunks.\n")
    return embeddings


# ─────────────────────────────────────────
# 3. RETRIEVE TOP-K RELEVANT CHUNKS
# ─────────────────────────────────────────
def retrieve(query: str, chunks: list[str], embeddings: np.ndarray,
             model: SentenceTransformer, top_k: int = 3) -> list[str]:
    """Find the most relevant chunks for a given query."""
    query_embedding = model.encode([query], normalize_embeddings=True)
    scores = np.dot(embeddings, query_embedding.T).flatten()
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [chunks[i] for i in top_indices]


# ─────────────────────────────────────────
# 4. GENERATE ANSWER WITH CLAUDE
# ─────────────────────────────────────────
def generate_answer(query: str, context_chunks: list[str]) -> str:
    """Use Claude to generate an answer based on retrieved context."""
    client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    context = "\n".join(f"- {chunk}" for chunk in context_chunks)

    prompt = f"""You are a helpful assistant. Use ONLY the context below to answer the question.
If the answer is not in the context, say "I don't have enough information to answer that."

Context:
{context}

Question: {query}

Answer:"""

    message = client.messages.create(
        model="claude-3-5-haiku-20241022",
        max_tokens=512,
        messages=[{"role": "user", "content": prompt}]
    )
    return message.content[0].text


# ─────────────────────────────────────────
# 5. MAIN CHAT LOOP
# ─────────────────────────────────────────
def main():
    print("=" * 50)
    print("        🤖 Simple RAG Chatbot")
    print("=" * 50)
    print("Type your question below. Type 'exit' to quit.\n")

    # Load model and knowledge base
    model = SentenceTransformer("all-MiniLM-L6-v2")
    chunks = load_knowledge_base("knowledge_base.txt")
    embeddings = build_vector_store(chunks, model)

    while True:
        query = input("You: ").strip()
        if not query:
            continue
        if query.lower() in ("exit", "quit"):
            print("Goodbye! 👋")
            break

        # Retrieve relevant chunks
        relevant_chunks = retrieve(query, chunks, embeddings, model, top_k=3)

        print("\n📄 Retrieved Context:")
        for i, chunk in enumerate(relevant_chunks, 1):
            print(f"  {i}. {chunk}")

        # Generate answer
        print("\n🤖 Claude's Answer:")
        answer = generate_answer(query, relevant_chunks)
        print(answer)
        print("\n" + "-" * 50 + "\n")


if __name__ == "__main__":
    main()
