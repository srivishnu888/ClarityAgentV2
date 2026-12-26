# FILE: clarityagent/src/clarityagent/logger.py
# (This is the complete, final version of the file with the ImportError fix)

import threading
import os
import json
import re
from datetime import datetime
from typing import Dict, Any, List, Tuple
# --- START CHANGE: Import BaseModel for type checking, remove incorrect CrewOutput import ---
from pydantic import BaseModel
# --- END CHANGE ---

class AuditLogger:
    _instance = None
    _lock = threading.Lock()
    LOG_DIR = "logs"
    INDEX_FILE = os.path.join(LOG_DIR, "audit_index.json")
    
    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(AuditLogger, cls).__new__(cls)
                cls._instance.current_session_data = None
                os.makedirs(cls.LOG_DIR, exist_ok=True)
            return cls._instance
            
    def start_session(self, ingestion_id: str):
        self.current_session_data = {
            "ingestion_id": ingestion_id, "start_time": datetime.now().isoformat(),
            "end_time": None, "processing_time_seconds": None,
            "tag_summary": {}, "rule_summary": {}, "log_entries": []
        }
        self._save_log()

    def _save_log(self):
        """Saves the current session data to its JSON file."""
        if self.current_session_data:
            session_log_path = os.path.join(self.LOG_DIR, f"{self.current_session_data['ingestion_id']}.json")
            with open(session_log_path, 'w', encoding='utf-8') as f:
                json.dump(self.current_session_data, f, indent=2)
  

    # --- START CHANGE: Smarter log content serialization without the faulty import ---
    def log(self, log_tuple: Tuple[str, Any, str]):
        """Adds a log entry and immediately saves the file, ensuring content is serializable."""
        if self.current_session_data:
            log_content = log_tuple[1]
            if isinstance(log_content, BaseModel):
                serializable_content = log_content.model_dump()
            elif not isinstance(log_content, (dict, list, str, int, float, bool, type(None))):
                serializable_content = str(log_content)
            else:
                serializable_content = log_content
            self.current_session_data["log_entries"].append((log_tuple[0], serializable_content, log_tuple[2]))
            self._save_log()

    def _parse_crew_result(self, result: Any) -> Dict:
        # This function handles content that might already be a dict or a string
        if isinstance(result, dict):
            return result
        
        raw_str = str(result)
        try:
            start_index = raw_str.find('{'); end_index = raw_str.rfind('}')
            if start_index != -1 and end_index > start_index:
                json_str = raw_str[start_index : end_index + 1]
                return json.loads(json_str)
            return {"audit_summary": raw_str}
        except (json.JSONDecodeError, TypeError):
            return {"audit_summary": raw_str}

    def end_session(self, final_state: Any):
        if not self.current_session_data: return
        end_time = datetime.now()
        start_time = datetime.fromisoformat(self.current_session_data["start_time"])
        self.current_session_data["end_time"] = end_time.isoformat()
        self.current_session_data["processing_time_seconds"] = round((end_time - start_time).total_seconds(), 2)
        
        tag_summary = {"created": 0, "reused": 0, "updated": 0, "tag_ids": []}
        if final_state and hasattr(final_state, 'chunk_tags_results'):
            for crew_result in final_state.chunk_tags_results.values():
                tool_output = self._parse_crew_result(crew_result)
                ids = tool_output.get("tag_ids", [])
                if isinstance(ids, list): tag_summary["tag_ids"].extend(ids)
                summary_str = tool_output.get("audit_summary", "")
                if summary_str:
                    created = re.search(r'Created:\s*(\d+)', summary_str); reused = re.search(r'Reused:\s*(\d+)', summary_str); updated = re.search(r'Updated:\s*(\d+)', summary_str)
                    if created: tag_summary["created"] += int(created.group(1))
                    if reused: tag_summary["reused"] += int(reused.group(1))
                    if updated: tag_summary["updated"] += int(updated.group(1))
        tag_summary["total"] = len(set(tag_summary["tag_ids"]))
        self.current_session_data["tag_summary"] = tag_summary

        rule_summary = {"created": 0, "reused": 0, "updated": 0, "rule_ids": []}
        if final_state and hasattr(final_state, 'chunk_rules_results'):
            for crew_result in final_state.chunk_rules_results.values():
                tool_output = self._parse_crew_result(crew_result)
                ids = tool_output.get("rule_ids", [])
                if isinstance(ids, list): rule_summary["rule_ids"].extend(ids)
                summary_str = tool_output.get("audit_summary", "")
                if summary_str:
                    created = re.search(r'Created:\s*(\d+)', summary_str); reused = re.search(r'Reused:\s*(\d+)', summary_str); updated = re.search(r'Updated:\s*(\d+)', summary_str)
                    if created: rule_summary["created"] += int(created.group(1))
                    if reused: rule_summary["reused"] += int(reused.group(1))
                    if updated: rule_summary["updated"] += int(updated.group(1))
        rule_summary["total"] = len(set(rule_summary["rule_ids"]))
        self.current_session_data["rule_summary"] = rule_summary

        self._save_log() # Save the final state
        self._update_index()
        self.current_session_data = None
        
    def _update_index(self):
        try:
            with open(self.INDEX_FILE, 'r') as f: index_data = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError): index_data = []
        
        session_metadata = {
            "ingestion_id": self.current_session_data["ingestion_id"],
            "start_time": self.current_session_data["start_time"],
            "end_time": self.current_session_data["end_time"],
            "processing_time_seconds": self.current_session_data["processing_time_seconds"],
            "tag_summary": self.current_session_data["tag_summary"],
            "rule_summary": self.current_session_data.get("rule_summary", {})
        }
        index_data = [d for d in index_data if d['ingestion_id'] != session_metadata['ingestion_id']]
        index_data.append(session_metadata)
        index_data.sort(key=lambda x: x['start_time'], reverse=True)

        with open(self.INDEX_FILE, 'w') as f: json.dump(index_data, f, indent=2)