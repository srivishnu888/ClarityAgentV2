import json
from typing import Type, List, Optional, Dict, Any
from pydantic import BaseModel, Field
from crewai.tools import BaseTool
import chromadb
from llama_index.core import VectorStoreIndex
from llama_index.vector_stores.chroma import ChromaVectorStore
from clarityagent.logger import AuditLogger
from datetime import datetime, timezone # Import datetime for time-based facts

class HybridSearchInput(BaseModel):
    enhanced_query: str = Field(..., description="The enhanced query to use for semantic search.")
    tag_ids: Optional[List[str]] = Field(None, description="An optional list of tag IDs to use for metadata filtering.")
    rule_ids: Optional[List[str]] = Field(None, description="An optional list of rule IDs to use for metadata filtering.")

class HybridSearchTool(BaseTool):
    name: str = "Hybrid Search Tool"
    description: str = "Performs a hybrid search and enriches the output with current time-based facts and logs its progress."
    args_schema: Type[BaseModel] = HybridSearchInput
    
    audit_logger: AuditLogger = None

    def _get_temporal_context(self) -> Dict[str, Any]:
        """Generates a dictionary of current time-based facts."""
        now_utc = datetime.now(timezone.utc)
        quarter = (now_utc.month - 1) // 3 + 1
        return {
            "current_date": now_utc.strftime("%Y-%m-%d"),
            "current_time_utc": now_utc.strftime("%H:%M:%S UTC"),
            "current_day_of_week": now_utc.strftime("%A"),
            "current_year": str(now_utc.year),
            "current_financial_quarter": f"Q{quarter} {now_utc.year}"
        }

    def _run(self, enhanced_query: str, tag_ids: List[str] = None, rule_ids: List[str] = None) -> Dict[str, Any]:
        
        log = lambda msg, title: self.audit_logger.log(('NOTE', msg, title)) if self.audit_logger else print(msg)

        RETRIEVAL_CANDIDATE_POOL_SIZE = 50
        
        log(f"Retrieving initial semantic candidates (top_k = {RETRIEVAL_CANDIDATE_POOL_SIZE})...", "Tool Step 1: Semantic Search")

        db_client = chromadb.PersistentClient(path="./chroma_db_main_rag")
        try:
            chroma_collection = db_client.get_collection("clarity_agent_smart_chunks")
        except ValueError:
            return {
                "retrieved_nodes": [{"error": "The 'clarity_agent_smart_chunks' database does not exist."}],
                "temporal_context": self._get_temporal_context()
            }

        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        index = VectorStoreIndex.from_vector_store(vector_store)

        retriever = index.as_retriever(similarity_top_k=RETRIEVAL_CANDIDATE_POOL_SIZE)
        source_nodes = retriever.retrieve(enhanced_query)
        
        log(f"Received {len(source_nodes)} candidate chunks based on text similarity.", "Tool Step 1: Semantic Search")

        if not source_nodes:
            return {
                "retrieved_nodes": [{"error": "No documents found matching the semantic query."}],
                "temporal_context": self._get_temporal_context()
            }

        log("Applying metadata filters to the candidate chunks...", "Tool Step 2: Metadata Filtering")
        filtered_nodes = []
        
        # --- START: NEW PRIORITIZED FILTERING LOGIC ---
        if rule_ids:
            # If rule_ids are provided, they take precedence. Filter ONLY on rules.
            #log(f"PRIORITY MODE: Filtering with RULE IDs only: {rule_ids}", "DEBUG: Filter Strategy")
            
            for node in source_nodes:
                node_id = node.metadata.get('ref_doc_id', 'UNKNOWN_ID')
                match_found = False
                
                try:
                    metadata_rule_ids = json.loads(node.metadata.get('rule_ids', '[]'))
                    if set(rule_ids).intersection(set(metadata_rule_ids)):
                        match_found = True
                except (json.JSONDecodeError, TypeError):
                    pass # Keep match_found as False if metadata is malformed

                if match_found:
                    log(f"✅ KEPT Chunk {node_id}. Reason: Matched a required Rule ID.", "DEBUG: Filter Decision")
                    filtered_nodes.append(node)
                else:
                    log(f"❌ SKIPPED Chunk {node_id}. Did not contain any of the required Rule IDs.", "DEBUG: Filter Decision")

        elif tag_ids:
            # If no rule_ids are provided, fall back to filtering ONLY on tags.
            log(f"FALLBACK MODE: Filtering with TAG IDs only: {tag_ids}", "DEBUG: Filter Strategy")
            
            for node in source_nodes:
                node_id = node.metadata.get('ref_doc_id', 'UNKNOWN_ID')
                match_found = False
                
                try:
                    metadata_tag_ids = json.loads(node.metadata.get('tag_ids', '[]'))
                    if set(tag_ids).intersection(set(metadata_tag_ids)):
                        match_found = True
                except (json.JSONDecodeError, TypeError):
                    pass # Keep match_found as False if metadata is malformed

                if match_found:
                    log(f"✅ KEPT Chunk {node_id}. Reason: Matched a required Tag ID.", "DEBUG: Filter Decision")
                    filtered_nodes.append(node)
                else:
                    log(f"❌ SKIPPED Chunk {node_id}. Did not contain any of the required Tag IDs.", "DEBUG: Filter Decision")
        else:
            # If no filters are provided at all, keep all semantically similar candidates.
            log("No filters (tags or rules) were provided. Keeping all candidates.", "DEBUG: Filter Strategy")
            filtered_nodes = source_nodes
        # --- END: NEW PRIORITIZED FILTERING LOGIC ---
        
        #log(f"Got {len(filtered_nodes)} chunks after applying filters.", "Tool Step 2: Metadata Filtering")
        
        if not filtered_nodes:
            return {
                "retrieved_nodes": [{"error": "No documents matched the specified tag or rule ID filters."}],
                "temporal_context": self._get_temporal_context()
            }

        #log("De-duplicating and formatting final results...", "Tool Step 3: Final Processing")
        unique_nodes = {node.metadata.get('ref_doc_id'): node for node in filtered_nodes if node.metadata.get('ref_doc_id')}
        retrieved_nodes_result = [{"score": node.get_score(), "content": node.get_content(), "metadata": node.metadata} for node in unique_nodes.values()]
        
        temporal_context_result = self._get_temporal_context()
        #log(f"Generated temporal context: {temporal_context_result['current_date']}", "Tool Step 4: Context Enrichment")

        final_output = {
            "retrieved_nodes": retrieved_nodes_result,
            "temporal_context": temporal_context_result
        }
        
        log(f"Success. Returning {len(retrieved_nodes_result)} nodes PLUS temporal context.", "Tool Step 5: Final Output")
        
        return final_output