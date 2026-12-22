
from pathlib import Path

import chromadb


class VectorStore:

    def __init__(
        self,
        collection_name: str = "coursemate_knowledge",
        persist_directory: str | None = None
    ):
        """
        Initialize a persistent ChromaDB vector store.
        """

        # Locate the project root
        project_root = Path(__file__).resolve().parents[2]

        if persist_directory is None:
            persist_directory = (
                project_root / "data" / "processed" / "chroma_db"
            )

        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        # Connect to persistent ChromaDB
        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory)
        )

        # Create or retrieve the collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None
        )

        print(f"Connected to collection: {collection_name}")

    def add_documents(self, chunks: list[dict], embeddings):
        """
        Store text chunks, their embeddings and metadata.
        """

        if not chunks:
            raise ValueError("No chunks provided")

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Number of chunks and embeddings must match"
            )

        ids = []
        documents = []
        metadatas = []

        for index, chunk in enumerate(chunks):

            metadata = chunk["metadata"]

            source = metadata["source"]
            page = metadata["page"]

            chunk_index = metadata.get("chunk_index", index)

            # Generate a deterministic unique ID
            chunk_id = (
                f"{source}::page-{page}::chunk-{chunk_index}"
            )

            ids.append(chunk_id)
            documents.append(chunk["text"])

            metadatas.append(metadata)

        # Insert new records or update existing IDs
        self.collection.upsert(
            ids=ids,
            embeddings=embeddings.tolist(),
            documents=documents,
            metadatas=metadatas
        )

        print(f"Successfully stored {len(ids)} chunks!")

    def get_count(self) -> int:
        """
        Return the total number of stored records.
        """

        return self.collection.count()
    
    def search(
        self,
        query_embedding,
        n_results: int = 5
    ) -> list[dict]:
        """
        Retrieve the most relevant chunks for a query embedding.
        """

        if n_results <= 0:
            raise ValueError("n_results must be greater than 0")

        if self.collection.count() == 0:
            return []

        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(n_results, self.collection.count()),
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        retrieved_chunks = []

        for i in range(len(results["ids"][0])):

            retrieved_chunks.append({
                "id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i]
            })

        return retrieved_chunks
