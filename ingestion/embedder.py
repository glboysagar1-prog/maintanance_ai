from sentence_transformers import SentenceTransformer

class Embedder:
    _instance = None
    _model = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(Embedder, cls).__new__(cls)
            cls._instance._initialize_model()
        return cls._instance

    def _initialize_model(self):
        if self._model is None:
            print("Loading sentence-transformers/all-MiniLM-L6-v2 model...")
            self._model = SentenceTransformer('all-MiniLM-L6-v2')
            print("Model loaded successfully.")

    def preprocess(self, text: str) -> str:
        """Lowercase, strip, and normalize text before embedding."""
        if not isinstance(text, str):
            text = str(text)
        return text.lower().strip()

    def embed_text(self, text: str) -> list[float]:
        """Generate embedding for a single text string."""
        processed_text = self.preprocess(text)
        embedding = self._model.encode(processed_text)
        return embedding.tolist()

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a batch of text strings."""
        processed_texts = [self.preprocess(text) for text in texts]
        embeddings = self._model.encode(processed_texts)
        return embeddings.tolist()
