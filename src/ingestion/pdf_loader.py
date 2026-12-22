
import pymupdf
from pathlib import Path

def load_pdf(
    file_path: str,
    source_name: str | None = None,
    password: str | None = None
) -> list[dict]:
    """
    Extract text from a PDF and preserve page metadata.

    Args:
        file_path: Actual path of the PDF document.
        source_name: Original filename to store in metadata.
        password: Optional password for encrypted PDFs.

    Returns:
        A list of dictionaries containing page text and metadata.

    Raises:
        FileNotFoundError: If the PDF does not exist.
        ValueError: If the file is invalid, encrypted or has no text.
    """

    pdf_path = Path(file_path)

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF file not found: {pdf_path}"
        )

    if not pdf_path.is_file():
        raise ValueError("The supplied path is not a file.")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    document_name = source_name or pdf_path.name

    try:
        with pymupdf.open(pdf_path) as doc:

            # Check whether the PDF is password protected
            if doc.needs_pass:
                if not password:
                    raise ValueError(
                        "This PDF is password protected. "
                        "Please provide its password."
                    )

                if not doc.authenticate(password):
                    raise ValueError(
                        "Incorrect PDF password."
                    )

            documents = []

            for page_number, page in enumerate(doc, start=1):

                text = page.get_text("text").strip()

                if not text:
                    continue

                documents.append({
                    "text": text,
                    "metadata": {
                        "source": document_name,
                        "page": page_number
                    }
                })

            if not documents:
                raise ValueError(
                    "No extractable text found in this PDF."
                )

            return documents

    except ValueError:
        raise

    except Exception as error:
        raise ValueError(
            f"Unable to read PDF: {error}"
        ) from error