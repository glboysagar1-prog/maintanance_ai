import os
import sys

# Add root directory to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from search.hybrid_search import HybridSearchEngine
from search.reranker import Reranker

def run_test():
    print("Initializing HybridSearchEngine (loading db and building index)...")
    search_engine = HybridSearchEngine()
    
    query = "Why is M-101 at risk of failure?"
    print(f"\n======================================================================\nQuery: '{query}'\n======================================================================")
    
    # Get top 5 hybrid results first
    print("\n--- BEFORE RERANKING (Top 5 Hybrid/RRF Results) ---")
    # Call directly to bypass reranking
    hybrid_candidates = search_engine.search(query, top_k=5)
    hybrid_dict = {}
    for i, res in enumerate(hybrid_candidates, 1):
        machine = res['metadata'].get('machine_id', 'Unknown')
        log_id = res.get('id', 'Unknown')
        score = res.get('rrf_score', 0.0)
        hybrid_dict[log_id] = {"rank": i, "score": score}
        print(f"  {i}. {machine} ({log_id}) | RRF Score: {score:.5f} | Note: '{res['document']}'")

    print("\n--- AFTER RERANKING (Cross-Encoder Re-Scoring) ---")
    # Now use the new pipeline method
    reranked = search_engine.search_and_rerank(query, top_k=5)
    
    for i, res in enumerate(reranked, 1):
        machine = res['metadata'].get('machine_id', 'Unknown')
        log_id = res.get('id', 'Unknown')
        rerank_score = res.get('rerank_score', 0.0)
        doc = res['document']
        
        old_info = hybrid_dict.get(log_id)
        if old_info:
            old_rank = old_info["rank"]
            old_score = old_info["score"]
            move = old_rank - i
            
            if move > 0:
                movement = f"(Moved UP ↑ {move} spot{'s' if move > 1 else ''} | Was #{old_rank})"
            elif move < 0:
                movement = f"(Moved DOWN ↓ {abs(move)} spot{'s' if abs(move) > 1 else ''} | Was #{old_rank})"
            else:
                movement = f"(No change | Remained #{old_rank})"
                
            print(f"\n#{i}. {machine} ({log_id}) {movement}")
            print(f"    RRF Score: {old_score:.5f} -> Rerank Score: {rerank_score:.5f}")
            print(f"    Note: '{doc}'")
        else:
            print(f"\n#{i}. {machine} ({log_id}) (NEW - Pulled from lower ranks > 5)")
            print(f"    Rerank Score: {rerank_score:.5f}")
            print(f"    Note: '{doc}'")

if __name__ == "__main__":
    run_test()
