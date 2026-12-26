# FILE: clarityagent/src/clarityagent/retrieval_flow.py
# (This is the final, corrected version with the missing 'typing' import)

import chromadb
import os
import uuid
from types import SimpleNamespace
import json
from typing import List, Dict, Any # --- THIS IS THE CRITICAL FIX ---

from clarityagent.crews.retrieval_crew.retrieval_crew import RetrievalCrew
from clarityagent.models.models import FinalAnswer, SourceNodeInfo
from clarityagent.logger import AuditLogger

class RetrievalFlow:
    def __init__(self):
        self.audit_logger = AuditLogger()
        # The crew is initialized just before kickoff to ensure fresh config
        self.retrieval_crew = RetrievalCrew(audit_logger=self.audit_logger).setup_crew()
        
        try:
            self.db_client = chromadb.PersistentClient(path="./chroma_db_main_rag")
            self.tags_collection = self.db_client.get_collection("master_tags")
            self.rules_collection = self.db_client.get_collection("master_rules")
            self.smart_chunks_collection = self.db_client.get_collection("clarity_agent_smart_chunks")
        except Exception as e:
            print(f"Error connecting to ChromaDB: {e}")
            self.db_client = None

    def _rehydrate_and_enrich_nodes(self, light_nodes: List[SourceNodeInfo]) -> List[Dict[str, Any]]:
        if not self.db_client or not light_nodes:
            return []
        
        ref_doc_ids = list(set(node.ref_doc_id for node in light_nodes))
        chunk_docs = self.smart_chunks_collection.get(ids=ref_doc_ids, include=["documents", "metadatas"])
        
        all_tag_ids, all_rule_ids = set(), set()
        for meta in chunk_docs['metadatas']:
            try:
                tags = json.loads(meta.get('tag_ids', '[]'))
                if isinstance(tags, list): all_tag_ids.update(tags)
            except (json.JSONDecodeError, TypeError): pass
            try:
                rules = json.loads(meta.get('rule_ids', '[]'))
                if isinstance(rules, list): all_rule_ids.update(rules)
            except (json.JSONDecodeError, TypeError): pass
            
        tags_details = self.tags_collection.get(ids=list(all_tag_ids), include=["metadatas", "documents"]) if all_tag_ids else {}
        rules_details = self.rules_collection.get(ids=list(all_rule_ids), include=["metadatas"]) if all_rule_ids else {}
        
        tags_map = {tags_details['ids'][i]: {"name": tags_details['metadatas'][i].get('tag_name'), "purpose": tags_details['documents'][i]} for i in range(len(tags_details.get('ids', [])))}
        rules_map = {rules_details['ids'][i]: {"name": rules_details['metadatas'][i].get('rule_name'), "type": rules_details['metadatas'][i].get('rule_type')} for i in range(len(rules_details.get('ids', [])))}

        enriched_nodes = []
        for i, doc_id in enumerate(chunk_docs['ids']):
            metadata = chunk_docs['metadatas'][i]
            tag_ids = json.loads(metadata.get('tag_ids', '[]'))
            rule_ids = json.loads(metadata.get('rule_ids', '[]'))
            enriched_nodes.append({
                "content": chunk_docs['documents'][i], "metadata": metadata,
                "tags": [{"id": tid, **tags_map[tid]} for tid in tag_ids if tid in tags_map],
                "rules": [{"id": rid, **rules_map[rid]} for rid in rule_ids if rid in rules_map],
            })
        return enriched_nodes

    def run_query(self, query_text: str, query_id: str, state_callback: object = None) -> SimpleNamespace:
        if not query_text:
            return None
        
        if state_callback:
            state_callback.current_query_log_id = query_id
        
        self.audit_logger.start_session(query_id)
        
        crew_kickoff_result = self.retrieval_crew.kickoff(inputs={'query': query_text})

        response_obj = None
        try:
            raw_data = crew_kickoff_result.raw if hasattr(crew_kickoff_result, 'raw') else str(crew_kickoff_result)
            data_dict = json.loads(raw_data)
            answer = data_dict.get('answer')
            source_nodes_raw = data_dict.get('source_nodes')

            if answer is None or source_nodes_raw is None:
                raise ValueError("Parsed output is missing 'answer' or 'source_nodes'")
            
            light_nodes = [SourceNodeInfo(**node) for node in source_nodes_raw]
            
            enriched_nodes = self._rehydrate_and_enrich_nodes(light_nodes)
            response_obj = SimpleNamespace(
                response=answer,
                source_nodes=enriched_nodes
            )

        except Exception as e:
            print(f"Error parsing crew output: {e}. Raw data: {crew_kickoff_result}")
            response_obj = SimpleNamespace(response="Error parsing crew output.", source_nodes=[])
        
        self.audit_logger.end_session(None)
        return response_obj