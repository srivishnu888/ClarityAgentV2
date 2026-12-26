# FILE: clarityagent/src/clarityagent/tools/combined_retrieval_tool.py
# (This is the final, corrected version that preserves your logic)

from typing import Type, List, Dict, Any, Optional
from pydantic import BaseModel, Field
from crewai.tools import BaseTool
import chromadb
from concurrent.futures import ThreadPoolExecutor
from numpy import dot
from numpy.linalg import norm
import os

# --- START: MODIFIED IMPORTS ---
# All your original imports are kept, we just add the necessary ones for the fix
from llama_index.core import VectorStoreIndex, Settings as LlamaSettings
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.gemini import Gemini
# --- END: MODIFIED IMPORTS ---

class CombinedRetrievalInput(BaseModel):
    tag_purposes: List[str] = Field(..., description="A list of tag purposes or descriptions to search for in the master tag database.")
    rule_description: Optional[str] = Field(default="", description="An optional natural language description of a rule to search for in the master rule database.")

class CombinedRetrievalTool(BaseTool):
    name: str = "Combined Tag and Rule Retrieval Tool"
    description: str = "Takes tag purposes and an optional rule description, searches the respective master databases in parallel, and returns a clean dictionary of matching IDs."
    args_schema: Type[BaseModel] = CombinedRetrievalInput
    embed_model: Any = None

    # --- START: CORRECTED __init__ METHOD ---
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Your original embed_model initialization is kept as it's used in your similarity calculation
        self.embed_model = OllamaEmbedding(model_name="nomic-embed-text")

        # THE FIX: This block explicitly configures LlamaIndex's global settings
        # for any operation performed by this tool instance. This prevents the
        # fallback to OpenAI that causes the API key error.
        try:
            LlamaSettings.embed_model = self.embed_model
            
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise ValueError("GEMINI_API_KEY environment variable is not set.")
            
            # The tool needs an LLM for reasoning during retrieval. We assign Gemini.
            LlamaSettings.llm = Gemini(model_name="models/gemini-1.5-pro-latest", api_key=api_key)
            print("[INFO] CombinedRetrievalTool: LlamaIndex settings configured successfully with Gemini and local embeddings.")
        except Exception as e:
            print(f"[CRITICAL ERROR] CombinedRetrievalTool failed to initialize LlamaIndex settings: {e}")
            raise
    # --- END: CORRECTED __init__ METHOD ---

    # All your custom methods below are preserved exactly as you wrote them.
    # They will now automatically use the LlamaSettings configured above.

    def _calculate_similarity(self, query_text: str, doc_text: str) -> float:
        try:
            query_embedding = self.embed_model.get_text_embedding(query_text)
            doc_embedding = self.embed_model.get_text_embedding(doc_text)
            cosine_sim = dot(query_embedding, doc_embedding) / (norm(query_embedding) * norm(doc_embedding))
            return float(cosine_sim)
        except Exception as e:
            print(f"[ERROR] Could not calculate similarity: {e}")
            return 0.0

    def _search_tags(self, tag_purposes: List[str], db_client) -> List[Dict]:
        all_results = []
        try:
            chroma_collection = db_client.get_collection("master_tags")
        except ValueError:
            return all_results
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        index = VectorStoreIndex.from_vector_store(vector_store)
        retriever = index.as_retriever(similarity_top_k=3)
        
        for purpose in tag_purposes:
            retrieved_nodes = retriever.retrieve(purpose)
            for node in retrieved_nodes:
                verified_score = self._calculate_similarity(purpose, node.get_content())
                all_results.append({
                    "query_purpose": purpose, "found_text": node.get_content(),
                    "id": node.node_id, "db_score": node.get_score(), "verified_score": verified_score
                })
        return all_results

    def _search_rules(self, rule_description: str, db_client) -> List[Dict]:
        all_results = []
        if not rule_description:
            return all_results
        try:
            chroma_collection = db_client.get_collection("master_rules")
        except ValueError:
            return all_results
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        index = VectorStoreIndex.from_vector_store(vector_store)
        retriever = index.as_retriever(similarity_top_k=4)
        
        retrieved_nodes = retriever.retrieve(rule_description)
        for node in retrieved_nodes:
            verified_score = self._calculate_similarity(rule_description, node.get_content())
            all_results.append({
                "query_description": rule_description, "found_text": node.get_content(),
                "id": node.node_id, "db_score": node.get_score(), "verified_score": verified_score
            })
        return all_results

    def _run(self, tag_purposes: List[str], rule_description: str = "") -> Dict[str, List[str]]:
        db_client = chromadb.PersistentClient(path="./chroma_db_main_rag")
        
        print("\n" + "="*50); print("--- [DEBUG] Combined Retrieval Tool Execution ---"); print("="*50)
        print(f"\n[RAW INPUT FROM AGENT]"); print(f"  - tag_purposes: {tag_purposes}"); print(f"  - rule_description: \"{rule_description}\"")
        
        with ThreadPoolExecutor(max_workers=2) as executor:
            future_tags = executor.submit(self._search_tags, tag_purposes, db_client)
            future_rules = executor.submit(self._search_rules, rule_description, db_client)
            
            tags_found = future_tags.result()
            rules_found = future_rules.result()
            
        print("\n" + "-"*50); print("[DETAILED SEARCH RESULTS]"); print(f"\n[RESULTS] Tags Found:")
        if not tags_found:
            print("  No tags found.")
        else:
            for tag in tags_found:
                status = "PASS" if tag['verified_score'] > 0.68 else "FAIL"
                print(f"  - Query: \"{tag['query_purpose']}\"")
                print(f"    - Found: \"{tag['found_text']}\" (ID: {tag['id']})")
                print(f"    - Scores -> Verified: {tag['verified_score']:.4f} [Threshold > 0.68 -> {status}]")

        print("\n" + "-"*50); print(f"\n[RESULTS] Rules Found:")
        if not rules_found:
            print("  No rules found.")
        else:
            for rule in rules_found:
                status = "PASS" if rule['verified_score'] > 0.7 else "FAIL"
                print(f"  - Query: \"{rule['query_description']}\"")
                print(f"    - Found: \"{rule['found_text']}\" (ID: {rule['id']})")
                print(f"    - Scores -> Verified: {rule['verified_score']:.4f} [Threshold > 0.7 -> {status}]")

        if any(item.get('db_score', 1.0) == 0.0 for item in tags_found + rules_found):
            print("\n[DIAGNOSTIC NOTE]: One or more 'DB Score' values are exactly 0.0.")
            print("  This can indicate an issue with the ChromaDB distance metric configuration.")

        print("\n" + "="*50 + "\n")
        
        tag_ids = [item['id'] for item in tags_found if item['verified_score'] > 0.68]
        rule_ids = [item['id'] for item in rules_found if item['verified_score'] > 0.7]
        
        return {
            "retrieved_tag_ids": list(set(tag_ids)),
            "retrieved_rule_ids": list(set(rule_ids))
        }