import os
import chromadb
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

client = chromadb.PersistentClient(
    path="./vector_db"
)

collection = client.get_or_create_collection(
    "company_docs"
)

folder = "documents"

for filename in os.listdir(folder):

    with open(
        os.path.join(folder, filename),
        "r",
        encoding="utf-8"
    ) as f:

        text = f.read()

    chunks = text.split("\n\n")

    for i, chunk in enumerate(chunks):

        embedding = model.encode(
            chunk
        ).tolist()

        collection.add(
            ids=[f"{filename}_{i}"],
            documents=[chunk],
            embeddings=[embedding]
        )

print("Done")