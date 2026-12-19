
from src.ingestion.pdf_loader import load_pdf
from src.ingestion.chunker import split_text

# Step 1: Load the PDF
documents = load_pdf("data/raw/lecture_notes.pdf")

# Step 2: Create chunks from every page
all_chunks = []

for document in documents:

    chunks = split_text(
        document["text"],
        chunk_size=1000,
        chunk_overlap=150
    )

    # Step 3: Preserve original page metadata
    for chunk in chunks:
        all_chunks.append({
            "text": chunk,
            "metadata": document["metadata"]
        })

# Step 4: Display results
print("Total pages:", len(documents))
print("Total chunks:", len(all_chunks))

print("\nFirst chunk:")
print(all_chunks[0])

print("\nFirst 10 chunk sizes:")

for i, chunk in enumerate(all_chunks[:10]):
    print(f"Chunk {i + 1}: {len(chunk['text'])} characters")


# Validation checks
assert len(all_chunks) > 0

assert all(
    len(chunk["text"]) <= 1000
    for chunk in all_chunks
)

assert all(
    "source" in chunk["metadata"]
    and "page" in chunk["metadata"]
    for chunk in all_chunks
)

print("\nAll chunk validation checks passed!")