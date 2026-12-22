
import time

from src.ingestion.pdf_loader import load_pdf
from src.ingestion.chunker import split_text
from src.embeddings.embedder import TextEmbedder
from src.retrieval.vector_store import VectorStore


# 1. Load PDF
documents = load_pdf("data/raw/lecture_notes.pdf")

# 2. Generate chunks and preserve metadata
all_chunks = []

for document in documents:

    chunks = split_text(document["text"])

    for chunk_index, chunk in enumerate(chunks):

        all_chunks.append({
            "text": chunk,
            "metadata": {
                **document["metadata"],
                "chunk_index": chunk_index
            }
        })

print("Total chunks:", len(all_chunks))


# 3. Generate embeddings
embedder = TextEmbedder()

texts = [chunk["text"] for chunk in all_chunks]

start_time = time.time()

embeddings = embedder.generate_embeddings(texts)

print(
    "Embedding generation time:",
    round(time.time() - start_time, 2),
    "seconds"
)


# 4. Initialize vector store
vector_store = VectorStore()


# 5. Store documents and embeddings
vector_store.add_documents(
    chunks=all_chunks,
    embeddings=embeddings
)


# 6. Verify storage
stored_count = vector_store.get_count()

print("\nVector Store Results")
print("--------------------")
print("Expected records:", len(all_chunks))
print("Stored records:", stored_count)

assert stored_count == len(all_chunks)

print("\nAll vector storage checks passed!")
