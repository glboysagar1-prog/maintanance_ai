import os
import json
import chromadb
from dotenv import load_dotenv

load_dotenv()
CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "./vectordb/chroma_store")
HISTORICAL_LOGS_PATH = os.getenv("HISTORICAL_LOGS_PATH", "./data/sample_logs/historical_logs.json")

class ChromaManager:
    def __init__(self):
        os.makedirs(CHROMA_DB_PATH, exist_ok=True)
        self.client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
        self.collection_name = 'maintenance_logs'
        self.collection = self.client.get_or_create_collection(name=self.collection_name)

    def add_log(self, log_dict, embedding):
        """Store log in ChromaDB."""
        log_id = log_dict.get("log_id")
        if not log_id:
            raise ValueError("log_dict must contain a 'log_id'")
            
        document = log_dict.get("note", "")
        
        # Metadata must be strings, ints, floats, or bools
        metadata = {}
        for k, v in log_dict.items():
            if isinstance(v, (str, int, float, bool)):
                metadata[k] = v
            elif isinstance(v, list):
                metadata[k] = ", ".join(map(str, v))
            else:
                metadata[k] = str(v)

        self.collection.add(
            ids=[log_id],
            documents=[document],
            embeddings=[embedding],
            metadatas=[metadata]
        )

    def search_by_embedding(self, embedding, machine_id=None, n=20):
        """Search similar logs by embedding."""
        where_clause = {"machine_id": machine_id} if machine_id else None
        
        results = self.collection.query(
            query_embeddings=[embedding],
            n_results=n,
            where=where_clause,
            include=['documents', 'metadatas', 'distances']
        )
        
        formatted_results = []
        if results['ids'] and results['ids'][0]:
            for i in range(len(results['ids'][0])):
                formatted_results.append({
                    "id": results['ids'][0][i],
                    "document": results['documents'][0][i],
                    "metadata": results['metadatas'][0][i],
                    "distance": results['distances'][0][i]
                })
        return formatted_results

    def get_all_documents(self):
        """Returns list of all log texts (e.g., for BM25)."""
        result = self.collection.get(include=['documents'])
        return result.get('documents', [])

    def get_all_metadata(self):
        """Returns list of all log metadata dicts."""
        result = self.collection.get(include=['metadatas'])
        return result.get('metadatas', [])

    def get_machine_logs(self, machine_id, limit=20):
        """Get logs for a specific machine."""
        result = self.collection.get(
            where={"machine_id": machine_id},
            include=['documents', 'metadatas'],
            limit=limit
        )
        logs = []
        for i in range(len(result['ids'])):
            log = result['metadatas'][i].copy()
            log['note'] = result['documents'][i]
            logs.append(log)
        return logs

    def get_all_machines(self):
        """Returns list of unique machine IDs."""
        metadatas = self.get_all_metadata()
        machines = set()
        for meta in metadatas:
            if "machine_id" in meta:
                machines.add(meta["machine_id"])
        return list(machines)

    def count_logs(self):
        """Returns integer count of logs in DB."""
        return self.collection.count()

    def load_historical_logs(self):
        """Loads JSON file into ChromaDB on first startup if DB is empty."""
        if self.count_logs() > 0:
            return # DB already populated
            
        if not os.path.exists(HISTORICAL_LOGS_PATH):
            print(f"Historical logs file not found at {HISTORICAL_LOGS_PATH}")
            return
            
        print(f"Loading historical logs from {HISTORICAL_LOGS_PATH}...")
        try:
            with open(HISTORICAL_LOGS_PATH, 'r', encoding='utf-8') as f:
                logs = json.load(f)
                
            from ingestion.embedder import Embedder
            embedder = Embedder()
            
            # Batch embedding
            notes = [log.get("note", "") for log in logs]
            embeddings = embedder.embed_batch(notes)
            
            # Batch insertion
            ids = [log["log_id"] for log in logs]
            documents = notes
            metadatas = []
            
            for log in logs:
                meta = {}
                for k, v in log.items():
                    if isinstance(v, (str, int, float, bool)):
                        meta[k] = v
                    elif isinstance(v, list):
                        meta[k] = ", ".join(map(str, v))
                    else:
                        meta[k] = str(v)
                metadatas.append(meta)
                
            self.collection.add(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas
            )
            print(f"Successfully loaded {len(logs)} historical logs into ChromaDB.")
        except Exception as e:
            print(f"Error loading historical logs: {e}")
