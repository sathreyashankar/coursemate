
from src.embeddings.embedder import TextEmbedder
from src.retrieval.vector_store import VectorStore


# --------------------------------------------------
# 1. Evaluation Dataset
# --------------------------------------------------

evaluation_data = [
    {
        "question": "What is add-one smoothing in Naive Bayes?",
        "relevant_chunks": {
            "lecture_notes.pdf::page-5::chunk-1",
            "lecture_notes.pdf::page-6::chunk-0",
            "lecture_notes.pdf::page-9::chunk-0"
        }
    },
    {
        "question": "Why do we use Laplace smoothing to avoid zero probabilities?",
        "relevant_chunks": {
            "lecture_notes.pdf::page-5::chunk-1",
            "lecture_notes.pdf::page-6::chunk-0"
        }
    }
]


# --------------------------------------------------
# 2. Initialise Embedding Model and Vector Database
# --------------------------------------------------

embedder = TextEmbedder()
vector_store = VectorStore()


# --------------------------------------------------
# 3. Precision@K
# --------------------------------------------------

def precision_at_k(retrieved_ids, relevant_ids, k):

    retrieved_top_k = retrieved_ids[:k]

    relevant_retrieved = sum(
        1 for chunk_id in retrieved_top_k
        if chunk_id in relevant_ids
    )

    return relevant_retrieved / k


# --------------------------------------------------
# 4. Recall@K
# --------------------------------------------------

def recall_at_k(retrieved_ids, relevant_ids, k):

    retrieved_top_k = retrieved_ids[:k]

    relevant_retrieved = sum(
        1 for chunk_id in retrieved_top_k
        if chunk_id in relevant_ids
    )

    return relevant_retrieved / len(relevant_ids)


# --------------------------------------------------
# 5. Reciprocal Rank
# --------------------------------------------------

def reciprocal_rank(retrieved_ids, relevant_ids):

    for rank, chunk_id in enumerate(retrieved_ids, start=1):

        if chunk_id in relevant_ids:
            return 1 / rank

    return 0.0


# --------------------------------------------------
# 6. Evaluate Retrieval
# --------------------------------------------------

K = 10

total_precision = 0
total_recall = 0
total_reciprocal_rank = 0

for item in evaluation_data:

    question = item["question"]
    relevant_ids = item["relevant_chunks"]

    print("\n" + "=" * 60)
    print("Question:", question)
    print("=" * 60)

    # Generate query embedding
    query_embedding = embedder.generate_embedding(question)

    # Retrieve top K chunks
    results = vector_store.search(
        query_embedding=query_embedding,
        n_results=K
    )

    # Extract retrieved chunk IDs
    retrieved_ids = [
        result["id"] for result in results
    ]

    # Calculate evaluation metrics
    precision = precision_at_k(
        retrieved_ids, relevant_ids, K
    )

    recall = recall_at_k(
        retrieved_ids, relevant_ids, K
    )

    rr = reciprocal_rank(
        retrieved_ids, relevant_ids
    )

    total_precision += precision
    total_recall += recall
    total_reciprocal_rank += rr

    # Display retrieved chunks
    print("\nRetrieved Chunks:")

    for rank, result in enumerate(results, start=1):

        is_relevant = result["id"] in relevant_ids

        print(
            f"{rank}. Page {result['metadata']['page']} "
            f"| Relevant: {is_relevant} "
            f"| Distance: {result['distance']:.4f}"
        )

    # Display metrics
    print("\nEvaluation Metrics:")

    print(f"Precision@{K}: {precision:.4f}")
    print(f"Recall@{K}:    {recall:.4f}")
    print(f"Reciprocal Rank: {rr:.4f}")


# --------------------------------------------------
# 7. Calculate Mean Metrics
# --------------------------------------------------

num_questions = len(evaluation_data)

mean_precision = total_precision / num_questions
mean_recall = total_recall / num_questions
mrr = total_reciprocal_rank / num_questions

print("\n" + "=" * 60)
print("FINAL RETRIEVAL EVALUATION")
print("=" * 60)

print(f"Mean Precision@{K}: {mean_precision:.4f}")
print(f"Mean Recall@{K}:    {mean_recall:.4f}")
print(f"Mean Reciprocal Rank (MRR): {mrr:.4f}")
