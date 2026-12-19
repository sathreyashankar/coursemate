
import pymupdf
from pathlib import Path


def load_pdf(file_path: str) -> list[dict]:
    """
    Extract text from a PDF and preserve page metadata.

    Args:
        file_path: Path to the PDF document.

    Returns:
        A list of dictionaries containing page text and metadata.
    """

    pdf_path = Path(file_path)

    # Check whether the PDF exists
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF file not found: {pdf_path}"
        )

    documents = []

    # Open the PDF
    with pymupdf.open(pdf_path) as doc:

        # Process each page
        for page_number, page in enumerate(doc, start=1):

            text = page.get_text("text").strip()

            # Skip pages without extractable text
            if not text:
                continue

            documents.append({
                "text": text,
                "metadata": {
                    "source": pdf_path.name,
                    "page": page_number
                }
            })

    return documents
