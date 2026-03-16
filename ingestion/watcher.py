import os
import json
import threading
from queue import Queue
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from colorama import Fore, Style, init
from dotenv import load_dotenv

from ingestion.log_parser import LogParser
from ingestion.embedder import Embedder
from vectordb.chroma_client import ChromaManager

init(autoreset=True)
load_dotenv()

LOGS_WATCH_PATH = os.getenv("LOGS_WATCH_PATH", "./data/logs")
PROCESSED_TRACKER_PATH = os.path.join(os.getenv("PROCESSED_LOGS_PATH", "./data/processed"), "processed_files.json")

class NewLogHandler(FileSystemEventHandler):
    def __init__(self, watcher_instance):
        self.watcher = watcher_instance

    def on_created(self, event):
        if not event.is_directory:
            ext = os.path.splitext(event.src_path)[1].lower()
            if ext in ['.json', '.txt', '.csv']:
                self.watcher._process_file(event.src_path)

class LogWatcher:
    def __init__(self):
        os.makedirs(LOGS_WATCH_PATH, exist_ok=True)
        os.makedirs(os.path.dirname(PROCESSED_TRACKER_PATH), exist_ok=True)
        
        self.queue = Queue()
        self.parser = LogParser()
        self.embedder = Embedder()
        self.db = ChromaManager()
        self.observer = Observer()
        self.handler = NewLogHandler(self)
        
        self.processed_files = self._load_tracker()
        self._lock = threading.Lock()

    def _load_tracker(self):
        if os.path.exists(PROCESSED_TRACKER_PATH):
            try:
                with open(PROCESSED_TRACKER_PATH, 'r') as f:
                    return set(json.load(f))
            except json.JSONDecodeError:
                return set()
        return set()

    def _save_tracker(self):
        with self._lock:
            with open(PROCESSED_TRACKER_PATH, 'w') as f:
                json.dump(list(self.processed_files), f)

    def _process_file(self, filepath):
        file_base = os.path.basename(filepath)
        if file_base in self.processed_files:
            return
            
        print(Fore.CYAN + f"\n[Watcher] Detected new file: {file_base}" + Style.RESET_ALL)
        
        # 1. Parse
        logs = self.parser.parse_file(filepath)
        if not logs:
            print(Fore.RED + f"[Watcher] Failed to parse any logs from {file_base}" + Style.RESET_ALL)
            return
            
        for log in logs:
            # 2. Embed
            note = log.get("note", "")
            embedding = self.embedder.embed_text(note)
            
            # 3. Store in ChromaDB
            try:
                self.db.add_log(log, embedding)
                print(Fore.GREEN + f"[Watcher] Processed & Stored Log: {log.get('log_id')} - {log.get('machine_id')}" + Style.RESET_ALL)
                
                # 4. Put in queue for potential agents to pick up
                self.queue.put(log)
            except Exception as e:
                print(Fore.RED + f"[Watcher] Error storing log {log.get('log_id')}: {e}" + Style.RESET_ALL)
        
        # Mark as processed
        with self._lock:
            self.processed_files.add(file_base)
        self._save_tracker()

    def start(self):
        """Begin watching in background thread."""
        self.observer.schedule(self.handler, LOGS_WATCH_PATH, recursive=False)
        self.observer.start()
        print(Fore.YELLOW + f"[Watcher] Started watching {LOGS_WATCH_PATH}" + Style.RESET_ALL)

    def stop(self):
        """Stop watching."""
        self.observer.stop()
        self.observer.join()
        print(Fore.YELLOW + f"[Watcher] Stopped watching." + Style.RESET_ALL)

    def get_new_logs(self):
        """Returns and clears the queue."""
        logs = []
        while not self.queue.empty():
            logs.append(self.queue.get())
        return logs
