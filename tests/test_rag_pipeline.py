from src.embeddings.embedder import TextEmbedder
from src.retrieval.vector_store import VectorStore
from src.generation.generator import GeminiGenerator

print("\nInitializing CourseMate...")

# 1. Load embedding model
embedder = TextEmbedder()

# 2. Connect to ChromaDB
vector_store = VectorStore()

# 3. Initialize Gemini
generator = GeminiGenerator()

# 4. Ask a question
question = "What is Laplace smoothing in Naive Bayes?"

print(f"\nStudent Question: {question}")

# 5. Convert question into an embedding
query_embedding = embedder.generate_embedding(question)

# 6. Retrieve relevant PDF chunks
retrieved_chunks = vector_store.search(
    query_embedding=query_embedding,
    n_results=5
)

print(f"\nRetrieved {len(retrieved_chunks)} chunks.")

# 7. Generate an answer using Gemini
answer = generator.generate_answer(
    question=question,
    retrieved_chunks=retrieved_chunks
)

print("\n" + "=" * 60)
print("COURSEMATE ANSWER")
print("=" * 60)
print(answer)
print("=" * 60)