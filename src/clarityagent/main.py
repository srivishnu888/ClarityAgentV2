# FILE: clarityagent/src/clarityagent/main.py
# (This file should be updated with the following content)

#!/usr/bin/env python
from pydantic import BaseModel, Field
from crewai.flow import Flow, listen, start
import hashlib
import chromadb
import os
import json
from dotenv import load_dotenv

import google.generativeai as genai
import ast

from llama_index.core import Document, VectorStoreIndex, StorageContext
from llama_index.core import Settings as LlamaSettings
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.core.node_parser import SentenceSplitter, SimpleNodeParser
from llama_index.vector_stores.chroma import ChromaVectorStore
from clarityagent.config import load_config
# --- START FIX: UILogger is removed as it no longer exists ---
from clarityagent.logger import AuditLogger
# --- END FIX ---
from clarityagent.log_config import flow_logger
from clarityagent.crews.tags_crew.tags_crew import TagsCrew
from clarityagent.crews.rule_crew.rule_crew import RuleCrew

class ChunkingState(BaseModel):
    text_to_ingest: str = Field(default="")
    child_chunks: list[str] = Field(default_factory=list)
    summary_chunk: str = Field(default="")
    chunk_tags_results: dict[str, str] = Field(default_factory=dict)
    chunk_rules_results: dict[str, str] = Field(default_factory=dict)
    ingestion_status: str = Field(default="Pending")

class ChunkingFlow(Flow[ChunkingState]):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.audit_logger = AuditLogger()
        self.config = load_config()
        self.db_client = chromadb.PersistentClient(path="./chroma_db_main_rag")
        
        try:
            timeout = 600.0
            embedding_model_name = self.config.get("embedding_llm", "nomic-embed-text:latest")
            LlamaSettings.embed_model = OllamaEmbedding(
                model_name=embedding_model_name, 
                request_timeout=timeout
            )
            # We don't log here because the audit session hasn't started
        except Exception as e:
            flow_logger.error(f"FATAL: Failed to initialize Ollama embedding model '{embedding_model_name}': {e}.")
            raise e
        
        smart_chunks_collection = self.db_client.get_or_create_collection("clarity_agent_smart_chunks")
        smart_chunks_vector_store = ChromaVectorStore(chroma_collection=smart_chunks_collection)
        self.smart_chunk_index = VectorStoreIndex.from_vector_store(smart_chunks_vector_store)

        splitter_type = self.config.get("splitter_type", "sentence")
        chunk_size = self.config.get("chunk_size", 1024)
        chunk_overlap = self.config.get("chunk_overlap", 50) if self.config.get("enable_overlap", True) else 0

        if splitter_type == "sentence":
            self.node_parser = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        else:
            self.node_parser = SimpleNodeParser.from_defaults(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        
        try:
            load_dotenv()
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise ValueError("GEMINI_API_KEY not found in .env file.")
            
            genai.configure(api_key=api_key)
            model_name = 'gemini-1.5-flash'
            self.llm = genai.GenerativeModel(model_name)
            self.llm.generate_content("ping")
        except Exception as e:
            flow_logger.error(f"FATAL: Failed to initialize Gemini LLM: {e}")
            # --- START FIX: Removed call to the non-existent UILogger ---
            # UILogger().log(('ERROR', f"Failed to initialize Gemini LLM: {e}. Check API key.", "Critical Error"))
            # --- END FIX ---
            raise e
            
        flow_logger.info("--- New ChunkingFlow Session Initialized ---")

    # ... The rest of the file (create_chunks, summarize_chunks, etc.) remains unchanged ...
    @start()
    def create_chunks(self):
        if not self.state.text_to_ingest:
            UILogger().log(('ERROR', "No text was provided to process.", "Critical Error"))
            self.flow_should_end = True
            return

        ingestion_id = hashlib.sha256(self.state.text_to_ingest.encode()).hexdigest()
        self.audit_logger.start_session(ingestion_id)
        
        self.audit_logger.log(('NOTE', "ChunkingFlow Session Initialized.", "System Status"))
        nodes = self.node_parser.get_nodes_from_documents([Document(text=self.state.text_to_ingest)])
        self.state.child_chunks = [node.get_content() for node in nodes]
        self.audit_logger.log(('NOTE', f"✅ Total {len(self.state.child_chunks)} child chunks created.", "Workflow Step"))

    @listen(create_chunks)
    def summarize_chunks(self):
        self.audit_logger.log(('NOTE', "Creating summary for each chunk...", "Workflow Step"))
        self.individual_summaries = []
        for i, chunk in enumerate(self.state.child_chunks):
            self.audit_logger.log(('NOTE', f"Summarizing chunk {i + 1}/{len(self.state.child_chunks)}...", "Sub-Task"))
            prompt = f"Provide a concise, one-sentence summary of the following text:\n\n---\n{chunk}\n---"
            response = self.llm.generate_content(prompt)
            summary = response.text
            self.individual_summaries.append(str(summary))
        self.audit_logger.log(('NOTE', "✅ All individual chunk summaries generated.", "Workflow Step"))

    @listen(summarize_chunks)
    def create_final_summary(self):
        self.audit_logger.log(('NOTE', "Creating final consolidated summary...", "Workflow Step"))
        combined_summaries = "\n- ".join(self.individual_summaries)
        chunk_size_limit = self.config.get("chunk_size", 1024)
        prompt = f"Combine these summaries into one coherent summary of the entire document, not exceeding {chunk_size_limit} tokens:\n- {combined_summaries}\n\nFinal Summary:"
        response = self.llm.generate_content(prompt)
        final_summary = response.text
        self.state.summary_chunk = str(final_summary)
        self.audit_logger.log(('NOTE', "✅ Final summary generated.", "Workflow Step"))

    @listen(create_final_summary)
    def generate_smart_tags(self):
        self.audit_logger.log(('NOTE', "Initializing Tags Crew for all chunks...", "Workflow Step"))
        chunks_to_process = {f"Child Chunk {i+1}": chunk for i, chunk in enumerate(self.state.child_chunks)}
        for name, chunk_text in chunks_to_process.items():
            if not chunk_text or not chunk_text.strip(): continue
            self.audit_logger.log(('NOTE', f"--- Starting Tags Crew for '{name}' ---", "Crew Execution"))
            tags_crew_builder = TagsCrew(audit_logger=self.audit_logger, db_client=self.db_client)
            crew_instance = tags_crew_builder.setup_crew()
            result = crew_instance.kickoff(inputs={"chunk": chunk_text})
            self.state.chunk_tags_results[name] = result
            self.audit_logger.log(('NOTE', f"✅ Tags Crew finished for '{name}'.", "Crew Execution"))

    @listen(generate_smart_tags)
    def extract_actionable_rules(self):
        self.audit_logger.log(('NOTE', "Initializing Rule Crew for all chunks...", "Workflow Step"))
        chunks_to_process = {f"Child Chunk {i+1}": chunk for i, chunk in enumerate(self.state.child_chunks)}
        for name, chunk_text in chunks_to_process.items():
            if not chunk_text or not chunk_text.strip(): continue
            self.audit_logger.log(('NOTE', f"--- Starting Rule Crew for '{name}' ---", "Crew Execution"))
            rule_crew_builder = RuleCrew(audit_logger=self.audit_logger, db_client=self.db_client)
            crew_instance = rule_crew_builder.setup_crew()
            result = crew_instance.kickoff(inputs={"chunk": chunk_text})
            self.state.chunk_rules_results[name] = result
            self.audit_logger.log(('NOTE', f"✅ Rule Crew finished for '{name}'.", "Crew Execution"))
            
    @listen(extract_actionable_rules)
    def ingest_smart_chunks(self):
        self.audit_logger.log(('NOTE', "Beginning final ingestion of Smart Chunks...", "Workflow Step"))
        nodes_to_ingest = []
        for i, chunk_text in enumerate(self.state.child_chunks):
            chunk_name = f"Child Chunk {i+1}"
            ref_doc_id = hashlib.sha256(chunk_text.encode()).hexdigest()

            # --- START FIX: Use .raw for reliable parsing ---
            tag_ids = []
            tag_result_obj = self.state.chunk_tags_results.get(chunk_name)
            if tag_result_obj and hasattr(tag_result_obj, 'raw'):
                try:
                    tag_result_json = ast.literal_eval(tag_result_obj.raw)
                    tag_ids = tag_result_json.get("tag_ids", [])
                except (json.JSONDecodeError, TypeError):
                    error_msg = f"Failed to parse JSON for tags on {chunk_name}."
                    self.audit_logger.log(('ERROR', error_msg, "Ingestion Error"))
                    # Log the problematic raw output for debugging
                    self.audit_logger.log(('NOTE', f"RAW TAG OUTPUT: {tag_result_obj.raw}", "DEBUG INFO"))
            
            rule_ids = []
            rule_result_obj = self.state.chunk_rules_results.get(chunk_name)
            if rule_result_obj and hasattr(rule_result_obj, 'raw'):
                try:
                    rule_result_json = ast.literal_eval(rule_result_obj.raw)
                    rule_ids = rule_result_json.get("rule_ids", [])
                except (json.JSONDecodeError, TypeError):
                    error_msg = f"Failed to parse JSON for rules on {chunk_name}."
                    self.audit_logger.log(('ERROR', error_msg, "Ingestion Error"))
                    # Log the problematic raw output for debugging
                    self.audit_logger.log(('NOTE', f"RAW RULE OUTPUT: {rule_result_obj.raw}", "DEBUG INFO"))
            # --- END FIX ---

            for tag_id in tag_ids:
                metadata = {"ref_doc_id": ref_doc_id, "tag_id": tag_id, "rule_id": "N/A"}
                node = Document(text=chunk_text, metadata=metadata)
                nodes_to_ingest.append(node)

            for rule_id in rule_ids:
                metadata = {"ref_doc_id": ref_doc_id, "tag_id": "N/A", "rule_id": rule_id}
                node = Document(text=chunk_text, metadata=metadata)
                nodes_to_ingest.append(node)

            if not tag_ids and not rule_ids:
                metadata = {"ref_doc_id": ref_doc_id, "tag_id": "N/A", "rule_id": "N/A"}
                node = Document(text=chunk_text, metadata=metadata)
                nodes_to_ingest.append(node)

        if nodes_to_ingest:
            self.smart_chunk_index.insert_nodes(nodes_to_ingest)
            self.audit_logger.log(('NOTE', f"✅ Successfully ingested {len(nodes_to_ingest)} document entries.", "Workflow Step"))
        
        self.state.ingestion_status = "Completed"

    @listen(ingest_smart_chunks)
    def flow_complete(self):
        self.audit_logger.log(('NOTE', "✅ Flow complete. All tasks finished.", "System Status"))
        self.audit_logger.end_session(self.state)

def kickoff():
    print("This function is for command-line testing if needed.")

def plot():
    flow = ChunkingFlow()
    flow.plot()

if __name__ == "__main__":
    kickoff()