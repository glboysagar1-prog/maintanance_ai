import os
import sys

# Add root folder to python path so we can import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vectordb.chroma_client import ChromaManager
from ingestion.embedder import Embedder

def run_test():
    print("1. Initializing ChromaManager...")
    db = ChromaManager()
    
    print("\n2. Loading historical logs (if empty)...")
    db.load_historical_logs()
    
    print("\n3. Count of logs loaded:")
    count = db.count_logs()
    print(f"Total logs in ChromaDB: {count}")
    
    if count == 0:
        print("ERROR: No logs loaded. Check historical_logs.json path.")
        return
        
    print("\n4. Testing a search query...")
    embedder = Embedder()
    query = "vibration and grinding noise"
    query = "temp spike and shutdown"
    query = "temp spike"
   
    print(f"Query: '{query}'")
    query_embedding = embedder.embed_text(query)
    
    print("\n5. Printing top 3 results...")
    results = db.search_by_embedding(query_embedding, n=3)
    
    for i, res in enumerate(results, 1):
        metadata = res['metadata']
        machine = metadata.get('machine_id', 'Unknown')
        severity = metadata.get('severity_hint', 'Unknown')
        log_date = metadata.get('timestamp', 'Unknown')
        
        print(f"\nResult {i} (Distance: {res['distance']:.4f})")
        print(f"Machine: {machine} | Severity: {severity} | Date: {log_date}")
        print(f"Note: {res['document']}")

if __name__ == "__main__":
    run_test()
