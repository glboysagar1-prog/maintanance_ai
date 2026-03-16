import os
import sys

# Add root directory to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from search.hybrid_search import HybridSearchEngine

def print_result_set(title, results, score_key="score"):
    print(f"\n[{title} Results]")
    if not results:
        print("No results found.")
    for i, res in enumerate(results[:3], 1):
        machine = res['metadata'].get('machine_id', 'Unknown')
        score = res[score_key]
        doc = res['document']
        print(f"  {i}. {machine} | Score: {score:.5f} | Note: '{doc}'")

def test_query(search_engine, query_name, query_text):
    print(f"\n{'='*70}\nTesting {query_name}: '{query_text}'\n{'='*70}")
    
    bm25 = search_engine.bm25_search(query_text, n=3)
    dense = search_engine.dense_search(query_text, n=3)
    hybrid = search_engine.search(query_text, top_k=3)
    
    print_result_set("Exact Keyword (BM25)", bm25)
    print_result_set("Semantic Vector (Dense)", dense)
    print_result_set("Merged Fusion (RRF)", hybrid, score_key="rrf_score")

def run_test():
    print("Initializing HybridSearchEngine (loading db and building index)...")
    search_engine = HybridSearchEngine()
    
    print(f"Total documents loaded into BM25 Index: {len(search_engine.documents)}")
    
    test_query(search_engine, "Query 1 (Keyword Heavy)", "M-101 vibration bearing")
    test_query(search_engine, "Query 2 (Semantic Intent)", "machine making unusual sound during operation")
    test_query(search_engine, "Query 3 (Mixed Urgency)", "grinding noise motor housing urgent")

if __name__ == "__main__":
    run_test()
