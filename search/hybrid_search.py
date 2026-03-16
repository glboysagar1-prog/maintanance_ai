from rank_bm25 import BM25Okapi
from ingestion.embedder import Embedder
from vectordb.chroma_client import ChromaManager
from search.reranker import Reranker

class HybridSearchEngine:
    def __init__(self):
        self.chroma = ChromaManager()
        self.embedder = Embedder()
        self.bm25_index = None
        self.documents = []
        self.metadatas = []
        self.ids = []
        self.refresh_index()

    def refresh_index(self):
        """Rebuilds the BM25 index from all documents in ChromaDB."""
        # Get all records from ChromaDB collection
        result = self.chroma.collection.get(include=['documents', 'metadatas'])
        
        if not result or not result.get('documents'):
            self.documents = []
            self.metadatas = []
            self.ids = []
            self.bm25_index = None
            return

        self.ids = result['ids']
        self.documents = result['documents']
        self.metadatas = result['metadatas']
        
        # Tokenize for BM25 (simple whitespace tokenization and lowercasing)
        tokenized_corpus = [doc.lower().split() for doc in self.documents]
        
        # Build index
        if tokenized_corpus:
            self.bm25_index = BM25Okapi(tokenized_corpus)

    def bm25_search(self, query, n=20):
        """Perform exact keyword search using BM25."""
        if not self.bm25_index:
            return []
            
        tokenized_query = query.lower().split()
        scores = self.bm25_index.get_scores(tokenized_query)
        
        # Format results
        results = []
        for i, score in enumerate(scores):
            if score > 0:
                results.append({
                    "id": self.ids[i],
                    "score": float(score),
                    "document": self.documents[i],
                    "metadata": self.metadatas[i]
                })
                
        # Sort descending by score
        results.sort(key=lambda x: x["score"], reverse=True)
        results = results[:n]
        
        # Normalize scores to 0-1 for easier understanding/comparison later
        if results:
            max_score = results[0]["score"]
            for r in results:
                if max_score > 0:
                    r["score"] = r["score"] / max_score
                    
        return results

    def dense_search(self, query, machine_id=None, n=20):
        """Perform semantic vector search using Embedder and ChromaDB."""
        query_embedding = self.embedder.embed_text(query)
        results = self.chroma.search_by_embedding(query_embedding, machine_id, n=n)
        
        formatted_results = []
        for r in results:
            # Convert cosine distance (0 to 2) to similarity score (higher is better)
            # Typically in chroma, metric is l2 or cosine distance. Assume distance.
            # Simpler conversion: 1 / (1 + distance) or max(0, 1 - distance)
            sim_score = max(0.0, 1.0 - r["distance"])
            formatted_results.append({
                "id": r["id"],
                "score": sim_score,
                "document": r["document"],
                "metadata": r["metadata"]
            })
            
        # Sort descending intentionally to enforce ranking
        formatted_results.sort(key=lambda x: x["score"], reverse=True)
        return formatted_results

    def rrf_fusion(self, bm25_results, dense_results, k=60):
        """Merge search results using Reciprocal Rank Fusion (RRF)."""
        rrf_scores = {}
        document_map = {}
        
        # Process BM25 rankings
        for rank, res in enumerate(bm25_results):
            doc_id = res["id"]
            rrf_score = 1.0 / (k + rank + 1)
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + rrf_score
            document_map[doc_id] = res
            
        # Process Dense rankings
        for rank, res in enumerate(dense_results):
            doc_id = res["id"]
            rrf_score = 1.0 / (k + rank + 1)
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + rrf_score
            if doc_id not in document_map:
                document_map[doc_id] = res
                
        # Format fused results
        fused_results = []
        for doc_id, score in rrf_scores.items():
            doc_data = document_map[doc_id].copy()
            doc_data["rrf_score"] = float(score)
            fused_results.append(doc_data)
            
        # Sort descending by RRF score
        fused_results.sort(key=lambda x: x["rrf_score"], reverse=True)
        return fused_results

    def search(self, query, machine_id=None, top_k=10):
        """Combined hybrid search returning the merged top results."""
        # 1. Get candidate lists
        bm25_res = self.bm25_search(query, n=20)
        dense_res = self.dense_search(query, machine_id, n=20)
        
        # Optional: pre-filter BM25 results by machine_id manually since
        # Chroma handles it natively but BM25Okapi doesn't natively filter
        if machine_id:
            bm25_res = [r for r in bm25_res if r["metadata"].get("machine_id") == machine_id]
        
        # 2. Fuse
        fused_res = self.rrf_fusion(bm25_res, dense_res)
        
        # 3. Limit to requested k
        final_results = fused_res[:top_k]
        
        print(f"Hybrid search: BM25({len(bm25_res)}) + Dense({len(dense_res)}) -> RRF merged to {len(fused_res)} total, returning top {len(final_results)}")
        return final_results

    def update_with_new_log(self, log_dict):
        """Update indices when a new log arrives dynamically."""
        # Store in Chroma
        note = log_dict.get("note", "")
        # The watcher already adds to Chroma normally, IF called directly here we would,
        # but the prompt implies this method updates the BM25 index corpus mainly.
        # Let's just do a full refresh to be perfectly safe, or append manually.
        self.refresh_index()

    def search_and_rerank(self, query, machine_id=None, top_k=5):
        """Final RAG pipeline search method with 3 stages: Keyword, Vector, and Cross-Encoder Rerank."""
        # 1. Get broader hybrid candidates (top 20)
        candidates = self.search(query, machine_id=machine_id, top_k=20)
        
        # 2. Rerank them
        reranker = Reranker()
        reranked_results = reranker.rerank(query, candidates, top_k=top_k)
        
        return reranked_results
