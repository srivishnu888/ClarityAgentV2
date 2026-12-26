# FILE: clarityagent/src/clarityagent/tools/tag_management_tool.py

import uuid
import json
import logging
from typing import Type, List, Dict, Any, Optional
from datetime import datetime
from pydantic import BaseModel, Field
from crewai.tools import BaseTool
from clarityagent.logger import AuditLogger # MODIFIED: Use the central AuditLogger
from clarityagent.models.models import SourcedTag
from clarityagent.config import load_config
from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.core import Settings as LlamaSettings
from llama_index.core.schema import TextNode
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding

logging.basicConfig(filename='tag_manager_audit.log', level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', filemode='w')
file_logger = logging.getLogger(__name__)

class TagManagerInput(BaseModel):
    tags: List[SourcedTag] = Field(..., description="A list of candidate tag objects to be processed.")

class TagManagementTool(BaseTool):
    name: str = "Tag Management Tool"
    description: str = "Processes candidate tags, validates them against a vector DB, reuses existing tags or creates new ones."
    args_schema: Type[BaseModel] = TagManagerInput

    # MODIFIED: Changed ui_logger to audit_logger to match the new system
    audit_logger: Optional[AuditLogger] = None
    db_collection: Optional[Any] = None
    index: Optional[VectorStoreIndex] = None
    query_engine: Optional[Any] = None
    _tool_llm: Optional[Ollama] = None
    
    class Config:
        arbitrary_types_allowed = True

    # MODIFIED: Changed ui_logger to audit_logger to match the new system
    def __init__(self, audit_logger: AuditLogger, db_client: Any, **kwargs):
        super().__init__(**kwargs)
        self.audit_logger = audit_logger # MODIFIED
        self.db_collection = db_client.get_or_create_collection(name="master_tags")
        config = load_config()
        timeout = 600.0
        LlamaSettings.llm = Ollama(model=config.get("summarization_llm", "llama3"), request_timeout=timeout)
        embedding_model_name = config.get("embedding_llm", "nomic-embed-text:latest")
        LlamaSettings.embed_model = OllamaEmbedding(model_name=embedding_model_name, request_timeout=timeout)
        self._tool_llm = LlamaSettings.llm
        vector_store = ChromaVectorStore(chroma_collection=self.db_collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        self.index = VectorStoreIndex.from_vector_store(vector_store, storage_context=storage_context)
        self.query_engine = self.index.as_query_engine(similarity_top_k=2)

    def _validate_match_with_llm(self, candidate_purpose: str, retrieved_purpose: str) -> Dict[str, Any]:
        prompt = f"""You are a precise data classification expert. Your task is to analyze two tag purposes and provide a structured JSON response.

**Follow these steps in your reasoning:**
1.  **Analyze Similarity:** Does the `existing_purpose` similar to the `candidate_purpose`, that is whether it would make sense to use these tags interchangebly?
2.  **Analyze Scope:** If they are similar, does the `candidate_purpose` contain a broader scope or include more concepts than the `existing_purpose`?
3.  **Synthesize:** If the scope is broader, create a new `suggested_purpose` that merges both concepts concisely.
4.  **Justify:** Briefly explain your reasoning for the `similar` and `update_existing` flags.

**Input Data:**
- **Candidate Purpose:** "{candidate_purpose}"
- **Existing Purpose:** "{retrieved_purpose}"

**Output Instruction:**
Respond ONLY with a single, clean JSON object. Do not add any conversational text, notes, or explanations outside of the JSON structure.

{{
  "similar": boolean,
  "update_existing": boolean,
  "justification": "<Your reasoning here>",
  "suggested_purpose": "<Your merged purpose here, or an empty string>"
}}
"""
        # MODIFIED: Changed ui_logger to audit_logger
        self.audit_logger.log(('PLAN', {"candidate": candidate_purpose, "existing": retrieved_purpose}, "LLM Validation Start"))
        
        try:
            response_object = self._tool_llm.complete(prompt)
            response_text = str(response_object)

            start_index = response_text.find('{')
            end_index = response_text.rfind('}')
            
            if start_index != -1 and end_index != -1 and end_index > start_index:
                json_string = response_text[start_index:end_index+1]
                parsed_response = json.loads(json_string)
            else:
                raise json.JSONDecodeError("Could not find a valid JSON object in the response.", response_text, 0)
            
            # MODIFIED: Changed ui_logger to audit_logger
            self.audit_logger.log(('OUTPUT', parsed_response, "LLM Validation Parsed"))
            return {
                "is_match": parsed_response.get("similar", False),
                "update_required": parsed_response.get("update_existing", False),
                "suggested_purpose": parsed_response.get("suggested_purpose", ""),
                "justification": parsed_response.get("justification", "No justification provided.")
            }
        except (json.JSONDecodeError, AttributeError, KeyError) as e:
            # MODIFIED: Changed ui_logger to audit_logger
            self.audit_logger.log(('ERROR', f"LLM response parsing failed: {e}. Raw: '{response_text}'", "LLM Validation"))
            file_logger.error(f"LLM response parsing failed. Raw: '{response_text}'. Error: {e}")
            return {"is_match": False, "update_required": False, "suggested_purpose": "", "justification": "LLM response parsing error."}


    def _run(self, tags: List[Dict[str, Any]]) -> dict:
        # MODIFIED: Changed ui_logger to audit_logger
        self.audit_logger.log(('PLAN', {"received_tags_count": len(tags), "tags": tags}, "Tool Run Started"))
        file_logger.info(f"Tool run started. Received {len(tags)} tags.")
        
        try:
            processed_tags = [SourcedTag(**tag) for tag in tags]
        except Exception as e:
            error_msg = f"CRITICAL: Input tag data is malformed and cannot be parsed. Error: {e}"
            # MODIFIED: Changed ui_logger to audit_logger
            self.audit_logger.log(('ERROR', error_msg, "Input Validation Failed"))
            file_logger.error(error_msg)
            return {"tag_ids": [], "audit_summary": "Failed due to malformed input."}

        final_tag_ids, reused_tags_details, created_tags_details, updated_tags_details = [], [], [], []

        for tag in processed_tags:
            # MODIFIED: Changed ui_logger to audit_logger
            self.audit_logger.log(('NOTE', f"Processing tag: '{tag.tag_name}'", "Tag Loop"))
            file_logger.info(f"--- Processing Candidate Tag: {tag.tag_name} | Purpose: {tag.tag_purpose} ---")

            search_result = self.query_engine.query(tag.tag_purpose)
            
            is_reused = False
            if search_result and search_result.source_nodes:
                # MODIFIED: Changed ui_logger to audit_logger
                self.audit_logger.log(('NOTE', f"Found {len(search_result.source_nodes)} potential match(es). Validating with LLM.", "Vector Search"))
                
                for node in search_result.source_nodes:
                    validation_result = self._validate_match_with_llm(tag.tag_purpose, node.get_content())
                    
                    is_match = validation_result.get("is_match", False)
                    update_required = validation_result.get("update_required", False)
                    justification = validation_result.get("justification", "N/A")

                    if update_required and not is_match:
                        # MODIFIED: Changed ui_logger to audit_logger
                        self.audit_logger.log(('ERROR', 'LLM contradiction! Forcing similarity=TRUE due to update request.', 'Logic Correction'))
                        file_logger.warning(f"LOGIC CORRECTION: Forcing similarity for '{tag.tag_purpose}'. Justification: {justification}")
                        is_match = True

                    if is_match:
                        existing_tag_id = node.node_id
                        
                        if update_required and validation_result.get("suggested_purpose"):
                            new_purpose = validation_result["suggested_purpose"]
                            original_metadata = node.metadata or {}
                            
                            self.db_collection.delete(ids=[existing_tag_id])
                            updated_node = TextNode(text=new_purpose, id_=existing_tag_id, metadata=original_metadata)
                            self.index.insert_nodes([updated_node])
                            
                            log_detail = { "action": "Reused with Update", "reused_tag_id": existing_tag_id, "llm_justification": justification, "candidate_purpose": tag.tag_purpose, "updated_purpose": new_purpose }
                            # MODIFIED: Changed ui_logger to audit_logger
                            self.audit_logger.log(('OUTPUT', log_detail, "✅ Decision: Reuse & Update"))
                            file_logger.info(f"ACTION: REUSE-UPDATE. ID: {existing_tag_id}. Reason: {justification}")
                            updated_tags_details.append(log_detail)
                        else:
                             log_detail = { "action": "Reused", "reused_tag_id": existing_tag_id, "llm_justification": justification, "candidate_purpose": tag.tag_purpose, "existing_purpose": node.get_content() }
                             # MODIFIED: Changed ui_logger to audit_logger
                             self.audit_logger.log(('OUTPUT', log_detail, "✅ Decision: Reuse"))
                             file_logger.info(f"ACTION: REUSE. ID: {existing_tag_id}. Reason: {justification}")
                             reused_tags_details.append(log_detail)

                        final_tag_ids.append(existing_tag_id)
                        is_reused = True
                        break 
                    else:
                        # MODIFIED: Changed ui_logger to audit_logger
                        self.audit_logger.log(('NOTE', f"LLM rejected match. Justification: {justification}", "LLM Validation"))
                
                if not is_reused:
                    # MODIFIED: Changed ui_logger to audit_logger
                    self.audit_logger.log(('NOTE', "No suitable existing tags found after LLM validation.", "Final Decision"))
            else:
                # MODIFIED: Changed ui_logger to audit_logger
                self.audit_logger.log(('NOTE', "No similar tags found in vector search.", "Vector Search"))

            if not is_reused:
                new_id = f"T_{uuid.uuid4().hex[:6].upper()}"
                metadata = {"tag_name": tag.tag_name, "created_at": datetime.now().isoformat()}
                new_node = TextNode(text=tag.tag_purpose, id_=new_id, metadata=metadata)
                self.index.insert_nodes([new_node])
                
                log_detail = {"new_tag_id": new_id, "tag_name": tag.tag_name, "purpose": tag.tag_purpose}
                # MODIFIED: Changed ui_logger to audit_logger
                self.audit_logger.log(('OUTPUT', log_detail, "📝 Decision: Create New Tag"))
                file_logger.info(f"ACTION: CREATE. New ID: {new_id}. Tag: '{tag.tag_name}'")
                final_tag_ids.append(new_id)
                created_tags_details.append(log_detail)
        
        summary = f"Tag management complete. Reused: {len(reused_tags_details)}, Updated: {len(updated_tags_details)}, Created: {len(created_tags_details)}."
        # MODIFIED: Changed ui_logger to audit_logger
        self.audit_logger.log(('OUTPUT', {"final_summary": summary, "final_ids": final_tag_ids}, "Tool Run Finished"))
        file_logger.info(f"--- Tool Run Finished. Summary: {summary} ---")
        return {"tag_ids": final_tag_ids, "audit_summary": summary}