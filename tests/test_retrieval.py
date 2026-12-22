
from src.embeddings.embedder import TextEmbedder
from src.retrieval.vector_store import VectorStore


# 1. Initialize the embedding model
embedder = TextEmbedder()

# 2. Initialize the existing persistent vector store
vector_store = VectorStore()

# 3. Ask a question
query = "Why do we use Laplace smoothing to avoid zero probabilities?"

print("\nStudent question:")
print(query)

# 4. Convert question into an embedding
query_embedding = embedder.generate_embedding(query)

print("\nQuery embedding dimensions:", len(query_embedding))

# 5. Retrieve the top 5 relevant chunks
results = vector_store.search(
    query_embedding=query_embedding,
    n_results=10
)

# 6. Display retrieved results
print("\nRetrieved Results")
print("=================")

for i, result in enumerate(results, start=1):

    print(f"\nResult {i}")
    print("-" * 50)

    print("ID:", result["id"])
    print("Source:", result["metadata"]["source"])
    print("Page:", result["metadata"]["page"])
    print("Distance:", round(result["distance"], 4))

    print("\nContent:")
    print(result["text"][:500])

    print("\n")
