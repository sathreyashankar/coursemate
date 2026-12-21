
from sentence_transformers import SentenceTransformer


class TextEmbedder:

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    ):
        """
        Load a pretrained sentence embedding model.
        """

        self.model_name = model_name

        print(f"Loading embedding model: {model_name}")

        self.model = SentenceTransformer(model_name)

        print("Embedding model loaded successfully!")

    def generate_embeddings(self, texts: list[str]):

        if not texts:
            raise ValueError("Input texts cannot be empty")

        if not all(
            isinstance(text, str) and text.strip()
            for text in texts
        ):
            raise ValueError(
                "All inputs must be non-empty strings"
            )

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=True
        )

        return embeddings

    def generate_embedding(self, text: str):
        """
        Convert a single text into a numerical vector.
        """

        return self.generate_embeddings([text])[0]
