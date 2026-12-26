import uuid
import json
import logging
from typing import Type, List, Dict, Any, Optional
from datetime import datetime
from pydantic import BaseModel, Field
from crewai.tools import BaseTool
from clarityagent.logger import AuditLogger
from clarityagent.models.models import SourcedTag
from clarityagent.config import load_config
from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.core import Settings as LlamaSettings
from llama_index.core.schema import TextNode, NodeWithScore
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.core.embeddings import BaseEmbedding
from scipy.spatial.distance import cosine

logging.basicConfig(filename='tag_manager_audit.log', level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', filemode='w')
file_logger = logging.getLogger(__name__)

class TagManagerInput(BaseModel):
    tags: List[SourcedTag] = Field(..., description="A list of candidate tag objects to be processed.")

class TagManagementTool(BaseTool):
    name: str = "Tag Management Tool"
    description: str = "For each tag, checks for similarity with existing tags. If similarity > 0.65, merges them and updates the existing tag; otherwise, creates a new tag."
    args_schema: Type[BaseModel] = TagManagerInput

    audit_logger: Optional[AuditLogger] = None
    db_collection: Optional[Any] = None
    index: Optional[VectorStoreIndex] = None
    query_engine: Optional[Any] = None
    _merge_llm: Optional[Ollama] = None
    
    class Config:
        arbitrary_types_allowed = True

    def __init__(self, audit_logger: AuditLogger, db_client: Any, **kwargs):
        super().__init__(**kwargs)
        self.audit_logger = audit_logger
        self.db_collection = db_client.get_or_create_collection(name="master_tags")
        
        # Setup for the merging LLM
        config = load_config()
        timeout = 600.0
        LlamaSettings.llm = Ollama(model=config.get("summarization_llm", "llama3"), request_timeout=timeout)
        embedding_model_name = config.get("embedding_llm", "nomic-embed-text:latest")
        LlamaSettings.embed_model = OllamaEmbedding(model_name=embedding_model_name, request_timeout=timeout)
        self._merge_llm = LlamaSettings.llm
        
        vector_store = ChromaVectorStore(chroma_collection=self.db_collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        self.index = VectorStoreIndex.from_vector_store(vector_store, storage_context=storage_context)
        # Configure query engine to return similarity scores
        self.query_engine = self.index.as_query_engine(similarity_top_k=1, include_similarity=True)

    def _get_embedding_similarity(self, text1: str, text2: str) -> float:
        """Calculates cosine similarity between two texts using the configured Ollama embedding model."""
        try:
            embed_model: BaseEmbedding = LlamaSettings.embed_model
            embedding1 = embed_model.get_text_embedding(text1)
            embedding2 = embed_model.get_text_embedding(text2)
            # Cosine similarity is 1 minus cosine distance
            similarity = 1 - cosine(embedding1, embedding2)
            return float(similarity)
        except Exception as e:
            self.audit_logger.log(('ERROR', f"Failed to calculate embedding similarity: {e}", "Embedding Error"))
            file_logger.error(f"Failed to calculate embedding similarity: {e}")
            return 0.0

    def _merge_tags_with_llm(self, candidate_tag: SourcedTag, existing_node: NodeWithScore) -> Dict[str, str]:
        """Uses an LLM to merge a candidate tag and an existing tag into a single, canonical tag."""
        
        existing_purpose = existing_node.get_content()
        existing_name = existing_node.metadata.get("tag_name", "UNKNOWN_TAG_NAME")

        prompt = f"""
You are a Master Taxonomist responsible for consolidating duplicate tags. You have been given two tags that are considered semantically similar. Your task is to merge them into a single, definitive tag.

**Guiding Principles:**
1.  **Create a Canonical Name:** The merged name should be concise and follow a `NOUN_VERB` or `GOAL_ACTION` format (e.g., `RISK_MITIGATE`, `PRODUCT_UNDERSTAND`).
2.  **Synthesize a Comprehensive Purpose:** The merged purpose should be a single, clear detailed enhanced sentence that combines the core intent of both original purposes. It should be broad enough to cover both but not so broad that it loses meaning.

**Input Tags:**
- **Candidate Tag:**
  - Name: "{candidate_tag.tag_name}"
  - Purpose: "{candidate_tag.tag_purpose}"
- **Existing Tag:**
  - Name: "{existing_name}"
  - Purpose: "{existing_purpose}"

**Your Task:**
Generate a merged tag name and a merged tag purpose.

**MANDATORY OUTPUT FORMAT:**
Respond ONLY with a single, clean JSON object. Do not add any conversational text, notes, or explanations outside of the JSON structure.

{{
  "merged_tag_name": "<Your new canonical tag name>",
  "merged_tag_purpose": "<Your new, single-sentence merged purpose>"
}}
"""
        self.audit_logger.log(('PLAN', {"candidate": candidate_tag.tag_purpose, "existing": existing_purpose}, "LLM Merge Start"))

        try:
            response_object = self._merge_llm.complete(prompt)
            response_text = str(response_object)

            start_index = response_text.find('{')
            end_index = response_text.rfind('}')
            
            if start_index != -1 and end_index != -1 and end_index > start_index:
                json_string = response_text[start_index:end_index+1]
                parsed_response = json.loads(json_string)
                self.audit_logger.log(('OUTPUT', parsed_response, "LLM Merge Parsed"))
                return {
                    "merged_tag_name": parsed_response.get("merged_tag_name"),
                    "merged_tag_purpose": parsed_response.get("merged_tag_purpose")
                }
            else:
                raise json.JSONDecodeError("Could not find a valid JSON object in the response.", response_text, 0)
        except (json.JSONDecodeError, AttributeError, KeyError) as e:
            self.audit_logger.log(('ERROR', f"LLM merge response parsing failed: {e}. Raw: '{response_text}'", "LLM Merge Error"))
            file_logger.error(f"LLM merge response parsing failed. Raw: '{response_text}'. Error: {e}")
            # Fallback to using the existing tag's info to prevent data loss
            return {"merged_tag_name": existing_name, "merged_tag_purpose": existing_purpose}


    def _run(self, tags: List[Dict[str, Any]]) -> dict:
        self.audit_logger.log(('PLAN', {"received_tags_count": len(tags), "tags": tags}, "Tool Run Started"))
        file_logger.info(f"Tool run started. Received {len(tags)} tags.")
        
        try:
            candidate_tags = [SourcedTag(**tag) for tag in tags]
        except Exception as e:
            error_msg = f"CRITICAL: Input tag data is malformed and cannot be parsed. Error: {e}"
            self.audit_logger.log(('ERROR', error_msg, "Input Validation Failed"))
            file_logger.error(error_msg)
            return {"tag_ids": [], "audit_summary": "Failed due to malformed input."}

        final_tag_ids, updated_tags_details, created_tags_details = [], [], []
        SIMILARITY_THRESHOLD = 0.65

        for tag in candidate_tags:
            self.audit_logger.log(('NOTE', f"Processing tag: '{tag.tag_name}'", "Tag Loop"))
            file_logger.info(f"--- Processing Candidate Tag: {tag.tag_name} | Purpose: {tag.tag_purpose} ---")

            search_result = self.query_engine.query(tag.tag_purpose)
            
            is_handled = False
            if search_result and search_result.source_nodes:
                top_node = search_result.source_nodes[0]
                
                # 1. Calculate similarity score using the new function
                similarity_score = self._get_embedding_similarity(tag.tag_purpose, top_node.get_content())

                # 2. Log the comparison details to the UI
                comparison_log = {
                    "candidate_tag": {
                        "name": tag.tag_name,
                        "purpose": tag.tag_purpose
                    },
                    "existing_tag": {
                        "name": top_node.metadata.get("tag_name", "N/A"),
                        "purpose": top_node.get_content()
                    },
                    "similarity_score": f"{similarity_score:.4f}",
                }
                self.audit_logger.log(('NOTE', comparison_log, "Similarity Comparison"))
                
                if similarity_score > SIMILARITY_THRESHOLD:
                    existing_tag_id = top_node.node_id
                    
                    # High similarity detected, merge and update
                    merge_result = self._merge_tags_with_llm(tag, top_node)
                    merged_name = merge_result["merged_tag_name"]
                    merged_purpose = merge_result["merged_tag_purpose"]

                    if not merged_name or not merged_purpose:
                         self.audit_logger.log(('ERROR', "LLM Merge returned empty fields. Skipping update.", 'Merge Failure'))
                    else:
                        original_metadata = top_node.metadata or {}
                        original_metadata["tag_name"] = merged_name
                        original_metadata["updated_at"] = datetime.now().isoformat()
                        
                        # Perform update by deleting old and inserting new with same ID
                        self.db_collection.delete(ids=[existing_tag_id])
                        updated_node = TextNode(text=merged_purpose, id_=existing_tag_id, metadata=original_metadata)
                        self.index.insert_nodes([updated_node])	
                        
                        # 3. Log the update action details to the UI
                        update_log_detail = { 
                            "action": "Merged & Updated", 
                            "updated_tag_id": existing_tag_id, 
                            "updated_name": merged_name,
                            "updated_purpose": merged_purpose
                        }
                        self.audit_logger.log(('OUTPUT', update_log_detail, "✅ Decision: Tag Updated"))
                        
                        file_logger.info(f"ACTION: UPDATE. ID: {existing_tag_id}. Score: {similarity_score:.4f}")
                        updated_tags_details.append(update_log_detail)
                        final_tag_ids.append(existing_tag_id)
                        is_handled = True

            if not is_handled:
                # This executes if no similar tags were found OR similarity was below threshold
                self.audit_logger.log(('NOTE', "Similarity score is low or no match found. Creating new tag.", "Final Decision"))
                
                new_id = f"T_{uuid.uuid4().hex[:6].upper()}"
                metadata = {"tag_name": tag.tag_name, "created_at": datetime.now().isoformat()}
                new_node = TextNode(text=tag.tag_purpose, id_=new_id, metadata=metadata)
                self.index.insert_nodes([new_node])
                
                log_detail = {"new_tag_id": new_id, "tag_name": tag.tag_name, "purpose": tag.tag_purpose}
                self.audit_logger.log(('OUTPUT', log_detail, "📝 Decision: Create New Tag"))
                file_logger.info(f"ACTION: CREATE. New ID: {new_id}. Tag: '{tag.tag_name}'")
                final_tag_ids.append(new_id)
                created_tags_details.append(log_detail)
        
        summary = f"Tag management complete. Updated: {len(updated_tags_details)}, Created: {len(created_tags_details)}."
        self.audit_logger.log(('OUTPUT', {"final_summary": summary, "final_ids": final_tag_ids}, "Tool Run Finished"))
        file_logger.info(f"--- Tool Run Finished. Summary: {summary} ---")
        return {"tag_ids": list(set(final_tag_ids)), "audit_summary": summary}