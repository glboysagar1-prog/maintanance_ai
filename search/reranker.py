import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

class Reranker:
    _instance = None
    _model = None
    _tokenizer = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(Reranker, cls).__new__(cls)
            cls._instance._initialize_model()
        return cls._instance

    def _initialize_model(self):
        if self._model is None:
            model_name = 'cross-encoder/ms-marco-MiniLM-L-6-v2'
            print(f"Loading reranker model: {model_name}...")
            self._tokenizer = AutoTokenizer.from_pretrained(model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(model_name)
            
            # Use GPU if available
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            # For Mac specifically, we can use MPS if available, but cpu is safe. Let's try mps.
            if torch.backends.mps.is_available() and self.device.type != 'cuda':
                self.device = torch.device("mps")
                
            self._model.to(self.device)
            self._model.eval()
            print(f"Reranker loaded: {model_name} on {self.device}")

    def rerank(self, query, candidates, top_k=10):
        """
        Rerank a list of candidate documents using the cross-encoder.
        candidates: list of dicts with at least 'document' key.
        """
        if not candidates:
            return []
            
        # 1. Create pairs
        pairs = [[query, doc["document"]] for doc in candidates]
        
        # 2. Tokenize in batch
        features = self._tokenizer(
            pairs, 
            padding=True, 
            truncation=True, 
            return_tensors="pt", 
            max_length=512
        ).to(self.device)
        
        # 3. Forward pass
        with torch.no_grad():
            scores = self._model(**features).logits.squeeze(-1)
            
        # 4. Get scores
        scores = scores.cpu().numpy().tolist()
        
        # Ensure scores is a list even if batch size was 1
        if not isinstance(scores, list):
            scores = [scores]
            
        # 5 & 6. Assign scores and sort
        reranked_candidates = []
        for i, candidate in enumerate(candidates):
            new_candidate = candidate.copy()
            new_candidate["rerank_score"] = float(scores[i])
            reranked_candidates.append(new_candidate)
            
        reranked_candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
        
        # 7. Return top K
        final_results = reranked_candidates[:top_k]
        
        # 8. Print
        print(f"Reranked {len(candidates)} candidates -> top {len(final_results)} selected")
        return final_results
