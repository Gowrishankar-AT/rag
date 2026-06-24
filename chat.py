import os
import chromadb
import requests
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()

# -----------------------------
# Load embedding model
# -----------------------------
model = SentenceTransformer("all-MiniLM-L6-v2")

# -----------------------------
# Load ChromaDB
# -----------------------------
client = chromadb.PersistentClient(path="./vector_db")
collection = client.get_collection("company_docs")

# -----------------------------
# API Key
# -----------------------------
GROQ_API_KEY = os.getenv("GROK_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in .env file")

print("API KEY LOADED:", GROQ_API_KEY[:8] + "...")

# -----------------------------
# Chat Loop
# -----------------------------
while True:
    question = input("\nAsk: ")

    if question.lower() in ["exit", "quit"]:
        break

    # -------------------------
    # Create embedding
    # -------------------------
    embedding = model.encode(question).tolist()

    # -------------------------
    # Retrieve context
    # -------------------------
    results = collection.query(
        query_embeddings=[embedding],
        n_results=3
    )

    docs = results.get("documents", [[]])[0]

    context = "\n".join(docs).strip()

    # -------------------------
    # IMPORTANT FIX:
    # If no context found
    # -------------------------
    if not context:
        context = "No relevant company policy found in database."

    # -------------------------
    # Strong RAG Prompt (FIX)
    # -------------------------
    prompt = f"""
You are a strict HR policy assistant for an IT company in India.

RULES:
- Answer ONLY using the context below.
- If answer is not in context, say: "I don't have information in the company policy."
- Do NOT use external knowledge.
- Do NOT guess.
- Be short and clear.

CONTEXT:
{context}

QUESTION:
{question}
"""

    # -------------------------
    # Call Groq API
    # -------------------------
    response = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json"
        },
        json={
            "model": "llama-3.1-8b-instant",
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.2
        }
    )

    try:
        answer = response.json()["choices"][0]["message"]["content"]
        print("\nAnswer:\n", answer)
    except Exception:
        print("\nError Response:\n", response.text)