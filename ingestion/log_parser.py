import os
import json
import csv
import uuid
import shutil
from datetime import datetime, timezone
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
PROCESSED_LOGS_PATH = os.getenv("PROCESSED_LOGS_PATH", "./data/processed")

class LogParser:
    def __init__(self):
        # Ensure processed directory exists
        os.makedirs(PROCESSED_LOGS_PATH, exist_ok=True)

    def parse_single(self, log_dict):
        """Clean and validate a single log dictionary."""
        cleaned_log = dict(log_dict)
        
        # Auto-generate log_id if missing
        if "log_id" not in cleaned_log or not cleaned_log["log_id"]:
            cleaned_log["log_id"] = f"LOG-{uuid.uuid4().hex[:8].upper()}"
            
        # Auto-generate timestamp if missing
        if "timestamp" not in cleaned_log or not cleaned_log["timestamp"]:
            cleaned_log["timestamp"] = datetime.now(timezone.utc).isoformat()
            
        # Validate machine_id format (M-XXX)
        machine_id = cleaned_log.get("machine_id", "")
        if not (machine_id.startswith("M-") and len(machine_id) == 5 and machine_id[2:].isdigit()):
            # Assign a default or keep the invalid one depending on strictness
            pass # We keep it as is for now, maybe add a warning in real world
            
        # Ensure lists are lists
        if "components_mentioned" in cleaned_log and isinstance(cleaned_log["components_mentioned"], str):
            # Try to parse string list
            try:
                # Basic string parsing for list
                cleaned_val = cleaned_log["components_mentioned"].strip('[]').replace("'", "").replace('"', "")
                cleaned_log["components_mentioned"] = [x.strip() for x in cleaned_val.split(',') if x.strip()]
            except:
                cleaned_log["components_mentioned"] = [cleaned_log["components_mentioned"]]
                
        return cleaned_log

    def parse_file(self, filepath):
        """Parse JSON, CSV, or TXT file and return a list of cleaned log dicts."""
        filepath = Path(filepath)
        logs = []
        
        if not filepath.exists():
            return logs

        try:
            if filepath.suffix.lower() == '.json':
                with open(filepath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        logs = [self.parse_single(item) for item in data]
                    elif isinstance(data, dict):
                        logs = [self.parse_single(data)]
                        
            elif filepath.suffix.lower() == '.csv':
                with open(filepath, 'r', encoding='utf-8') as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        logs.append(self.parse_single(row))
                        
            elif filepath.suffix.lower() == '.txt':
                # Simplified TXT parsing: assume whole file is one log note if not structured
                with open(filepath, 'r', encoding='utf-8') as f:
                    content = f.read().strip()
                if content:
                    logs.append(self.parse_single({"note": content}))
            
            # Store successfully parsed file in processed directory
            if logs:
                dest_path = os.path.join(PROCESSED_LOGS_PATH, filepath.name)
                # handle name collision
                if os.path.exists(dest_path):
                    base = filepath.stem
                    suffix = filepath.suffix
                    dest_path = os.path.join(PROCESSED_LOGS_PATH, f"{base}_{uuid.uuid4().hex[:4]}{suffix}")
                shutil.move(str(filepath), dest_path)
                
        except Exception as e:
            print(f"Error parsing file {filepath}: {e}")
            
        return logs
