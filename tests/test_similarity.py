
from sentence_transformers import SentenceTransformer, util

# Load model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# Example sentences
sentences = [
    "What is add-one smoothing in Naive Bayes?",
    "Explain Laplace smoothing in text classification.",
    "How do I calculate the derivative of a function?",
    "Why do we use smoothing to avoid zero probabilities?"
]

# Generate embeddings
embeddings = model.encode(
    sentences,
    convert_to_tensor=True
)

# Compare the first sentence with every other sentence
similarities = util.cos_sim(
    embeddings[0],
    embeddings
)[0]

print("\nSimilarity with the first sentence:\n")

for sentence, score in zip(sentences, similarities):
    print(f"Score: {score.item():.4f}")
    print(f"Sentence: {sentence}\n")
