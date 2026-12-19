
from src.ingestion.pdf_loader import load_pdf

pdf_path = "data/raw/lecture_notes.pdf"

documents = load_pdf(pdf_path)

print("Total pages extracted:", len(documents))

print("\nFirst extracted document:")
print(documents[0])

print("\nPage-wise character counts:")

for document in documents:
    print(
        f"Page {document['metadata']['page']} | "
        f"Characters: {len(document['text'])}"
    )
