import threading
import os
import json
import re
from datetime import datetime
from typing import Dict, Any, List, Tuple
from pydantic import BaseModel
import ast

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
                cls._instance.active_chunk_name = "__global__" # Default context
                os.makedirs(cls.LOG_DIR, exist_ok=True)
            return cls._instance
            
    def start_session(self, ingestion_id: str):
        self.active_chunk_name = "__global__"
        self.current_session_data = {
            "ingestion_id": ingestion_id, "start_time": datetime.now().isoformat(),
            "end_time": None, "processing_time_seconds": None,
            "tag_summary": {}, "rule_summary": {},
            "chunk_logs": {"__global__": []} # Always start with this structure
        }
        self._save_log()

    def set_active_chunk(self, chunk_name: str):
        """Sets the context for logging to a specific chunk."""
        self.active_chunk_name = chunk_name
        if self.current_session_data:
            self.current_session_data["chunk_logs"].setdefault(chunk_name, [])

    def _save_log(self):
        """Saves the current session data to its JSON file."""
        if self.current_session_data:
            session_log_path = os.path.join(self.LOG_DIR, f"{self.current_session_data['ingestion_id']}.json")
            with open(session_log_path, 'w', encoding='utf-8') as f:
                json.dump(self.current_session_data, f, indent=2)

    def log(self, log_tuple: Tuple[str, Any, str]):
        """Adds a log entry to the currently active chunk context."""
        if self.current_session_data:
            log_content = log_tuple[1]
            if isinstance(log_content, BaseModel):
                serializable_content = log_content.model_dump()
            elif not isinstance(log_content, (dict, list, str, int, float, bool, type(None))):
                serializable_content = str(log_content)
            else:
                serializable_content = log_content

            if self.active_chunk_name not in self.current_session_data["chunk_logs"]:
                self.current_session_data["chunk_logs"][self.active_chunk_name] = []
            
            # --- START: THIS IS THE FIX ---
            # The variable 'log_type' was undefined. It should be log_tuple[0].
            self.current_session_data["chunk_logs"][self.active_chunk_name].append((log_tuple[0], serializable_content, log_tuple[2]))
            # --- END: THIS IS THE FIX ---
            self._save_log()

    def _parse_crew_result(self, result: Any) -> Dict:
        """
        Robustly parses a dictionary from a crew's raw output.
        """
        if isinstance(result, dict):
            return result
        
        raw_str = getattr(result, 'raw', str(result))

        try:
            return ast.literal_eval(raw_str)
        except (ValueError, SyntaxError):
            return {"audit_summary": raw_str}

    def end_session(self, final_state: Any):
        if not self.current_session_data: return
        
        end_time = datetime.now()
        start_time = datetime.fromisoformat(self.current_session_data["start_time"])
        self.current_session_data["end_time"] = end_time.isoformat()
        self.current_session_data["processing_time_seconds"] = round((end_time - start_time).total_seconds(), 2)
        
        ingestion_id = self.current_session_data.get("ingestion_id", "")

        # Check if this is a query session (identified by the "query_" prefix)
        if ingestion_id.startswith("query_"):
            # This is a retrieval query log. Reformat the structure before saving.
            global_logs = self.current_session_data.get("chunk_logs", {}).get("__global__", [])
            self.current_session_data["log_entries"] = global_logs
            del self.current_session_data["chunk_logs"]
            
            # Set default empty summaries for queries
            self.current_session_data["tag_summary"] = {"created": 0, "reused": 0, "updated": 0, "tag_ids": [], "total": 0}
            self.current_session_data["rule_summary"] = {"created": 0, "reused": 0, "updated": 0, "rule_ids": [], "total": 0}

        else:
            # This is an ingestion log. Process it as before.
            self.set_active_chunk("__global__")
            
            def extract_count(summary_str: str, key: str) -> int:
                match = re.search(rf'{key}:\s*(\d+)', summary_str, re.IGNORECASE)
                return int(match.group(1)) if match else 0

            tag_summary = {"created": 0, "reused": 0, "updated": 0, "tag_ids": []}
            if final_state and hasattr(final_state, 'chunk_tags_results'):
                all_tag_ids = []
                for crew_result in final_state.chunk_tags_results.values():
                    tool_output = self._parse_crew_result(crew_result)
                    ids = tool_output.get("tag_ids", [])
                    if isinstance(ids, list): all_tag_ids.extend(ids)
                    summary_str = tool_output.get("audit_summary", "")
                    if summary_str:
                        tag_summary["created"] += extract_count(summary_str, 'Created')
                        tag_summary["reused"] += extract_count(summary_str, 'Reused')
                        tag_summary["updated"] += extract_count(summary_str, 'Updated')
                tag_summary["tag_ids"] = list(set(all_tag_ids))
                tag_summary["total"] = len(tag_summary["tag_ids"])
            
            self.current_session_data["tag_summary"] = tag_summary

            rule_summary = {"created": 0, "reused": 0, "updated": 0, "rule_ids": []}
            if final_state and hasattr(final_state, 'chunk_rules_results'):
                all_rule_ids = []
                for crew_result in final_state.chunk_rules_results.values():
                    tool_output = self._parse_crew_result(crew_result)
                    ids = tool_output.get("rule_ids", [])
                    if isinstance(ids, list): all_rule_ids.extend(ids)
                    summary_str = tool_output.get("audit_summary", "")
                    if summary_str:
                        rule_summary["created"] += extract_count(summary_str, 'Created')
                        rule_summary["reused"] += extract_count(summary_str, 'Reused')
                rule_summary["rule_ids"] = list(set(all_rule_ids))
                rule_summary["total"] = len(rule_summary["rule_ids"])
            
            self.current_session_data["rule_summary"] = rule_summary

        self._save_log()
        self._update_index()
        self.current_session_data = None
        
    def _update_index(self):
        try:
            with open(self.INDEX_FILE, 'r', encoding='utf-8') as f: index_data = json.load(f)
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

        with open(self.INDEX_FILE, 'w', encoding='utf-8') as f: json.dump(index_data, f, indent=2)