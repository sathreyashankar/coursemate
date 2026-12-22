import sys
import hashlib
import tempfile
from pathlib import Path
import streamlit as st

MAX_FILE_SIZE_MB = 20
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

# Make project modules accessible when Streamlit runs this file
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion.pdf_loader import load_pdf
from src.ingestion.chunker import split_text
from src.embeddings.embedder import TextEmbedder
from src.retrieval.vector_store import VectorStore
from src.generation.generator import GeminiGenerator


st.set_page_config(
    page_title="CourseMate",
    page_icon="📚",
    layout="wide"
)


@st.cache_resource
def get_embedder():
    return TextEmbedder()


@st.cache_resource
def get_generator():
    return GeminiGenerator()


st.title("📚 CourseMate")
st.subheader("Your AI-powered learning companion")
st.write("Upload your lecture PDF and ask questions grounded in its content.")

uploaded_file = st.file_uploader(
    "Upload a PDF document",
    type=["pdf"]
)

if uploaded_file:

    if uploaded_file.size > MAX_FILE_SIZE_BYTES:
        st.error(
            f"File too large! Please upload a PDF "
            f"smaller than {MAX_FILE_SIZE_MB} MB."
        )
        st.stop()

    file_bytes = uploaded_file.getvalue()
    document_hash = hashlib.sha256(file_bytes).hexdigest()[:16]

    st.success(f"Selected: {uploaded_file.name}")

    if st.button("Process PDF", type="primary"):
        try:
            with st.spinner("Processing your PDF..."):
                # Save upload temporarily for PDF extraction
                with tempfile.NamedTemporaryFile(
                    suffix=".pdf",
                    delete=False
                ) as temp_file:
                    temp_file.write(file_bytes)
                    temp_path = Path(temp_file.name)

                try:
                    documents = load_pdf(
                        str(temp_path),
                        source_name=uploaded_file.name
                    )
                finally:
                    temp_path.unlink(missing_ok=True)

                if not documents:
                    raise ValueError(
                        "No extractable text found in this PDF."
                    )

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

                if not all_chunks:
                    raise ValueError(
                        "No text chunks could be generated."
                    )

                embedder = get_embedder()

                embeddings = embedder.generate_embeddings(
                    [chunk["text"] for chunk in all_chunks]
                )

                # Each PDF gets its own ChromaDB collection
                vector_store = VectorStore(
                    collection_name=f"coursemate_{document_hash}"
                )

                vector_store.add_documents(
                    chunks=all_chunks,
                    embeddings=embeddings
                )

                st.session_state["processed_document"] = {
                    "hash": document_hash,
                    "name": uploaded_file.name,
                    "chunk_count": len(all_chunks)
                }

            st.success(
                f"PDF processed successfully! "
                f"{len(all_chunks)} chunks indexed."
            )

        except FileNotFoundError:
            st.error("The uploaded PDF could not be accessed.")

        except ValueError as error:
            st.warning(f"Unable to process this PDF: {error}")

        except Exception as error:
            st.error(
                "Something went wrong while processing your PDF. "
                "Please try again or upload another document."
            )
            print(f"PDF processing error: {error}")


# Show the question interface only after processing this upload
processed = st.session_state.get("processed_document")

if uploaded_file and processed:
    if processed["hash"] == document_hash:

        st.divider()
        st.subheader("💬 Ask your document")

        st.caption(
            f"Active document: {processed['name']} "
            f"({processed['chunk_count']} chunks)"
        )

        question = st.text_input(
            "What would you like to learn?",
            placeholder="What is Laplace smoothing in Naive Bayes?"
        )

        if st.button("Ask CourseMate") and question.strip():
            try:
                with st.spinner("Searching your PDF and generating an answer..."):
                    embedder = get_embedder()

                    vector_store = VectorStore(
                        collection_name=f"coursemate_{document_hash}"
                    )

                    query_embedding = embedder.generate_embedding(
                        question
                    )

                    retrieved_chunks = vector_store.search(
                        query_embedding=query_embedding,
                        n_results=5
                    )

                    generator = get_generator()

                    answer = generator.generate_answer(
                        question=question,
                        retrieved_chunks=retrieved_chunks
                    )

                st.markdown("### CourseMate's Answer")
                st.markdown(answer)

                with st.expander("View retrieved source passages"):
                    for index, chunk in enumerate(
                        retrieved_chunks,
                        start=1
                    ):
                        st.markdown(
                            f"**Passage {index} — "
                            f"Page {chunk['metadata']['page']}**"
                        )
                        st.write(chunk["text"])
                        st.caption(
                            f"Cosine distance: "
                            f"{chunk['distance']:.4f}"
                        )

            except ValueError as error:
                st.warning(f"Unable to answer your question: {error}")

            except Exception as error:
                st.error(
                    "CourseMate couldn't generate an answer right now. "
                    "Please try again in a moment."
                )
                print(f"Question answering error: {error}")

elif processed and not uploaded_file:
    st.info("Upload your PDF again to continue with that document.")
