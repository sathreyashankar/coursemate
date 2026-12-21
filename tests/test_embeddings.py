
import time

from src.ingestion.pdf_loader import load_pdf
from src.ingestion.chunker import split_text
from src.embeddings.embedder import TextEmbedder


# 1. Load PDF
documents = load_pdf("data/raw/lecture_notes.pdf")

# 2. Generate chunks
all_chunks = []

for document in documents:
    chunks = split_text(document["text"])

    for chunk in chunks:
        all_chunks.append({
            "text": chunk,
            "metadata": document["metadata"]
        })

# 3. Initialize embedding model
embedder = TextEmbedder()

# 4. Extract chunk text
texts = [chunk["text"] for chunk in all_chunks]

# 5. Generate embeddings
start_time = time.time()

embeddings = embedder.generate_embeddings(texts)

end_time = time.time()

# 6. Inspect output
print("\nEmbedding Results")
print("-----------------")

print("Total chunks:", len(texts))
print("Embedding shape:", embeddings.shape)
print("Embedding data type:", embeddings.dtype)
print("Time taken:", round(end_time - start_time, 2), "seconds")

print("\nFirst embedding:")
print(embeddings[0])

print("\nFirst embedding dimensions:", len(embeddings[0]))
