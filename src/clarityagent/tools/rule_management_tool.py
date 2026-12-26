# FILE: clarityagent/src/clarityagent/tools/rule_management_tool.py
# (This is the complete, final version of the file with justification logic)

import uuid
import json
import logging
import re
from typing import Type, List, Dict, Any, Optional
from datetime import datetime
from pydantic import BaseModel, Field
from crewai.tools import BaseTool
from clarityagent.logger import AuditLogger
from clarityagent.models.models import SourcedRule, StructuredRule
from clarityagent.config import load_config
from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.core import Settings as LlamaSettings
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.core.schema import TextNode
from llama_index.vector_stores.chroma import ChromaVectorStore
import google.generativeai as genai
import os

file_logger = logging.getLogger(__name__)

class RuleManagerInput(BaseModel):
    rules: List[SourcedRule] = Field(..., description="A list of candidate rule objects to be processed.")

class RuleManagementTool(BaseTool):
    name: str = "Rule Management Tool"
    description: str = "Processes candidate BFS rules, validates them against a master rule database using semantic search, and reuses or creates rules to ensure governance."
    args_schema: Type[BaseModel] = RuleManagerInput

    audit_logger: Optional[AuditLogger] = None
    db_collection: Optional[Any] = None
    index: Optional[VectorStoreIndex] = None
    query_engine: Optional[Any] = None
    _tool_llm: Optional[genai.GenerativeModel] = None
    
    class Config:
        arbitrary_types_allowed = True

    def __init__(self, audit_logger: AuditLogger, db_client: Any, **kwargs):
        super().__init__(**kwargs)
        self.audit_logger = audit_logger
        self.db_collection = db_client.get_or_create_collection(name="master_rules")
        
        try:
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key: raise ValueError("GEMINI_API_KEY is not set.")
            genai.configure(api_key=api_key)
            self._tool_llm = genai.GenerativeModel('gemini-1.5-pro')
        except Exception as e:
            self.audit_logger.log(('ERROR', f"Failed to initialize Gemini: {e}", "Tool Init Failure"))
            raise

        config = load_config()
        timeout = 600.0
        embedding_model_name = config.get("embedding_llm", "nomic-embed-text:latest")
        LlamaSettings.embed_model = OllamaEmbedding(model_name=embedding_model_name, request_timeout=timeout)
        ollama_model_name = config.get("summarization_llm", "llama3")
        LlamaSettings.llm = Ollama(model=ollama_model_name, request_timeout=timeout)
            
        vector_store = ChromaVectorStore(chroma_collection=self.db_collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        self.index = VectorStoreIndex.from_vector_store(vector_store, storage_context=storage_context)
        self.query_engine = self.index.as_query_engine(similarity_top_k=1)

    def _create_semantic_description(self, rule: StructuredRule) -> str:
        param_str = ", ".join([f"{k.replace('_', ' ')} is '{v}'" for k, v in rule.additional_parameters.items()])
        return f"A business rule of type '{rule.rule_type}' that specifies: {param_str}."

    # --- START CHANGE: Updated validation function to return a dictionary with justification ---
    def _is_functional_duplicate(self, candidate_rule: StructuredRule, existing_rule_json: str) -> Dict:
        prompt = f"""You are a highly intelligent Rule Validation Expert. Your task is to determine if a 'candidate' rule is a functional duplicate of an 'existing' rule by comparing their semantic meaning, not just their exact text.

**Core Principle: Semantic Equivalence**
Two rules are functional duplicates if they enforce the exact same business logic. This requires you to intelligently normalize and compare their parameters.

**Analysis Steps & Reasoning:**
1.  **Parse Existing Rule:** First, mentally parse the `existing_rule_json` into its `rule_type` and `parameters`.
2.  **Compare `rule_type`:** Are the `rule_type` values semantically identical? (e.g., 'ELIGIBILITY_CRITERIA' is the same as 'ELIGIBILITY_RULE').
3.  **Compare Parameter Keys:** Do the parameter dictionaries from both rules represent the same set of concepts?
    -   Treat synonyms as identical (e.g., `max_ltv` is the same as `maximum_ltv`).
    -   Ignore underscores or minor formatting differences.
4.  **Compare Normalized Parameter Values:** For each semantically matched parameter key, are the values functionally the same?
    -   **Numbers/Percentages:** `95%` is the same as `0.95`.
    -   **Dates:** `Aug 10th, 2025` is the same as `2025-08-10`.
    -   **Text:** `First-Time Buyer Advantage 95` is the same as `"First-Time Buyer Advantage 95"`.
5.  **Formulate Decision & Justification:**
    -   If the `rule_type` and all normalized parameters are semantically equivalent, the decision is `true`. Your justification must confirm this equivalence.
    -   If there is any functional difference in the `rule_type` or any parameter value, the decision is `false`. Your justification must pinpoint the exact parameter that differs and explain why (e.g., "The decision is 'false' because the candidate's 'max_ltv' of 0.95 is different from the existing rule's value of 0.90.").

**Candidate Rule:**
-   Type: `{candidate_rule.rule_type}`
-   Parameters: `{candidate_rule.additional_parameters}`

**Existing Rule (from database):**
-   JSON: {existing_rule_json}

**Required Output:**
Respond ONLY with a single, raw JSON object in the following format.
{{
  "is_duplicate": boolean,
  "justification": "<Your detailed reasoning, explaining how you applied the Semantic Equivalence principle>"
}}
"""
        self.audit_logger.log(('PLAN', {"candidate": candidate_rule.model_dump(), "existing": existing_rule_json}, "LLM Validation Start"))
        try:
            response = self._tool_llm.generate_content(prompt)
            match = re.search(r'\{.*\}', response.text, re.DOTALL)
            if match:
                decision_json = json.loads(match.group(0))
            else:
                raise json.JSONDecodeError("No JSON object found", response.text, 0)
            
            self.audit_logger.log(('OUTPUT', decision_json, "LLM Validation Response"))
            return decision_json
        except Exception as e:
            self.audit_logger.log(('ERROR', f"LLM validation failed: {e}", "LLM Validation"))
            return {"is_duplicate": False, "justification": "LLM validation failed, defaulting to non-duplicate."}
    # --- END CHANGE ---

    def _run(self, rules: List[Dict[str, Any]]) -> dict:
        self.audit_logger.log(('PLAN', {"received_rules_count": len(rules)}, "Rule Tool Run Started"))
        try:
            processed_rules = [SourcedRule(**rule) for rule in rules]
        except Exception as e:
            self.audit_logger.log(('ERROR', f"Malformed rule data: {e}", "Input Validation Failed"))
            return {"rule_ids": [], "audit_summary": "Failed due to malformed input."}

        final_rule_ids, reused_rules, created_rules = [], [], []

        for sourced_rule in processed_rules:
            candidate_rule = sourced_rule.rule
            semantic_query = self._create_semantic_description(candidate_rule)
            
            search_result = self.query_engine.query(semantic_query)
            
            is_reused = False
            if search_result and search_result.source_nodes:
                node = search_result.source_nodes[0]
                existing_rule_json = node.metadata.get("structured_rule_json")
                
                # --- START CHANGE: Process the dictionary output ---
                if existing_rule_json:
                    validation_result = self._is_functional_duplicate(candidate_rule, existing_rule_json)
                    if validation_result.get("is_duplicate"):
                        final_rule_ids.append(node.node_id)
                        reuse_log = {
                            "reused_rule_id": node.node_id,
                            "candidate_name": candidate_rule.rule_name,
                            "justification": validation_result.get("justification", "N/A")
                        }
                        reused_rules.append(reuse_log)
                        self.audit_logger.log(('OUTPUT', reuse_log, "✅ Decision: Reuse Rule"))
                        is_reused = True
                # --- END CHANGE ---

            if not is_reused:
                new_id = f"R_{uuid.uuid4().hex[:8].upper()}"
                metadata = {
                    "rule_name": candidate_rule.rule_name, "rule_type": candidate_rule.rule_type,
                    "created_at": datetime.now().isoformat(), "source_text": sourced_rule.source_text,
                    "structured_rule_json": candidate_rule.model_dump_json()
                }
                new_node = TextNode(text=semantic_query, id_=new_id, metadata=metadata)
                self.index.insert_nodes([new_node])
                final_rule_ids.append(new_id)
                created_rules.append({"new_rule_id": new_id, "rule_name": candidate_rule.rule_name})
                self.audit_logger.log(('OUTPUT', created_rules[-1], "📝 Decision: Create New Rule"))
        
        summary = f"Rule management complete. Reused: {len(reused_rules)}, Created: {len(created_rules)}."
        return {"rule_ids": list(set(final_rule_ids)), "audit_summary": summary}