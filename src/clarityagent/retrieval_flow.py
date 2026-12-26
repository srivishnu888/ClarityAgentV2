# FILE: clarityagent/src/clarityagent/retrieval_flow.py
# (This version includes the robust JSON parsing logic)

import chromadb
import os
import uuid
from types import SimpleNamespace
import json
from typing import List, Dict, Any

from clarityagent.crews.retrieval_crew.retrieval_crew import RetrievalCrew
from clarityagent.models.models import FinalAnswer, SourceNodeInfo
from clarityagent.logger import AuditLogger

import google.generativeai as genai
from llama_index.core import VectorStoreIndex
from llama_index.vector_stores.chroma import ChromaVectorStore
from dotenv import load_dotenv


class RetrievalFlow:
    def __init__(self):
        self.audit_logger = AuditLogger()
        self.retrieval_crew = RetrievalCrew(audit_logger=self.audit_logger).setup_crew()
        
        try:
            self.db_client = chromadb.PersistentClient(path="./chroma_db_main_rag")
            self.tags_collection = self.db_client.get_collection("master_tags")
            self.rules_collection = self.db_client.get_collection("master_rules")
            self.smart_chunks_collection = self.db_client.get_collection("clarity_agent_smart_chunks")
            
            load_dotenv()
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key: raise ValueError("GEMINI_API_KEY not found.")
            genai.configure(api_key=api_key)
            self.llm = genai.GenerativeModel('gemini-1.5-pro')

            smart_chunks_vector_store = ChromaVectorStore(chroma_collection=self.smart_chunks_collection)
            self.smart_chunk_index = VectorStoreIndex.from_vector_store(smart_chunks_vector_store)

        except Exception as e:
            print(f"Error connecting to ChromaDB or initializing models: {e}")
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

    def run_query(self, query_text: str, query_id: str, retrieval_mode: str, state_callback: object = None) -> SimpleNamespace:
        if not query_text:
            return None
        
        if state_callback:
            state_callback.current_query_log_id = query_id
        
        self.audit_logger.start_session(query_id)

        response_obj = None
        crew_kickoff_result = "N/A" # Initialize for error logging
        try:
            if retrieval_mode == "clarity_agent":
                self.audit_logger.log(('NOTE', "Starting Retrieval using Clarity Agent Crew...", "Execution Mode"))
                crew_kickoff_result = self.retrieval_crew.kickoff(inputs={'query': query_text})
                raw_data = crew_kickoff_result.raw if hasattr(crew_kickoff_result, 'raw') else str(crew_kickoff_result)

                # --- START: ROBUST JSON PARSING LOGIC ---
                clean_json_str = raw_data
                # Step 1: Find the start of the JSON object
                json_start_index = clean_json_str.find('{')
                if json_start_index != -1:
                    # Step 2: Find the end of the JSON object
                    json_end_index = clean_json_str.rfind('}')
                    if json_end_index > json_start_index:
                        clean_json_str = clean_json_str[json_start_index : json_end_index + 1]
                
                # Step 3: Parse the cleaned string
                data_dict = json.loads(clean_json_str)
                # --- END: ROBUST JSON PARSING LOGIC ---

                answer = data_dict.get('answer')
                source_nodes_raw = data_dict.get('source_nodes')

                if answer is None or source_nodes_raw is None:
                    raise ValueError("Parsed crew output is missing 'answer' or 'source_nodes'")
                
                light_nodes = [SourceNodeInfo(**node) for node in source_nodes_raw]

            else: # "normal" retrieval mode
                self.audit_logger.log(('NOTE', "Starting Normal RAG Retrieval...", "Execution Mode"))
                retriever = self.smart_chunk_index.as_retriever(similarity_top_k=50)
                retrieved_nodes = retriever.retrieve(query_text)
                self.audit_logger.log(('NOTE', f"Retrieved {len(retrieved_nodes)} chunks from vector store.", "Normal RAG"))

                if not retrieved_nodes:
                    return SimpleNamespace(response="I could not find any relevant documents to answer your question.", source_nodes=[])
                
                context_str = "\n\n---\n\n".join([node.get_content() for node in retrieved_nodes])
                prompt = f"""You are a professional Q&A assistant. Use the following retrieved context to answer the user's question. Your answer must be based solely on the provided context. If the context does not contain the answer, state that you could not find the information.

Context:
---
{context_str}
---

Question: {query_text}

Answer:"""
                
                self.audit_logger.log(('NOTE', "Synthesizing final answer with Gemini...", "Normal RAG"))
                response = self.llm.generate_content(prompt)
                answer = response.text
                
                light_nodes = []
                for node in retrieved_nodes:
                    if node.metadata and 'ref_doc_id' in node.metadata:
                        light_nodes.append(SourceNodeInfo(ref_doc_id=node.metadata['ref_doc_id']))

            enriched_nodes = self._rehydrate_and_enrich_nodes(light_nodes)
            response_obj = SimpleNamespace(
                response=answer,
                source_nodes=enriched_nodes
            )

        except Exception as e:
            error_msg = f"Error during retrieval: {e}"
            print(f"{error_msg}. Raw data (if any): {crew_kickoff_result}")
            self.audit_logger.log(('ERROR', error_msg, "Flow Execution Failed"))
            response_obj = SimpleNamespace(response="An error occurred during the retrieval process.", source_nodes=[])
        
        self.audit_logger.end_session(None)
        return response_obj