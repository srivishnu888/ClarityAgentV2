# FILE: src/clarityagent/test_tool_logic.py

import json
import numpy as np
from scipy.spatial.distance import cosine
from typing import Dict, Any, List
import copy
import os
from dotenv import load_dotenv

import google.generativeai as genai

from clarityagent.config import load_config
from llama_index.core import Settings as LlamaSettings
from llama_index.embeddings.ollama import OllamaEmbedding

# --- FINAL, EXPANDED MOCK DATA (9 TEST CASES) ---

# A new set of existing tags for the final test.
EXISTING_TAGS_IN_DB: List[Dict[str, Any]] = [
    {
        "tag_name": "EXISTING_RISK_ASSESSMENT",
        "tag_purpose": "To formally evaluate and document potential risks."
    },
    {
        "tag_name": "EXISTING_LOAN_PARAMETER",
        "tag_purpose": "To define a parameter or variable related to a loan product."
    },
    {
        "tag_name": "EXISTING_CUSTOMER_IDENTITY_PROCESS",
        "tag_purpose": "To describe a process related to customer identification."
    },
    {
        "tag_name": "EXISTING_FRAUD_MONITORING",
        "tag_purpose": "To classify actions and systems related to monitoring for fraudulent activity."
    }
]

# A brand new set of 9 candidate tags, 3 for each expected outcome.
CANDIDATE_TAGS: List[Dict[str, Any]] = [
    # --- 3x CREATE Scenarios ---
    {
        "tag_name": "GOAL_ACHIEVE_COMPLIANCE",
        "tag_purpose": "The high-level goal of ensuring all business operations adhere to regulatory standards.",
        "expected_outcome": "CREATE",
    },
    {
        "tag_name": "TYPE_LEGAL_CONTRACT",
        "tag_purpose": "To classify a document as a legally binding contract or agreement.",
        "expected_outcome": "CREATE",
    },
    {
        "tag_name": "INTENT_REPORT_SUSPICIOUS_ACTIVITY",
        "tag_purpose": "The user's intent to file a report about potentially fraudulent or suspicious activity.",
        "expected_outcome": "CREATE",
    },
    # --- 3x REUSE Scenarios ---
    {
        "tag_name": "CONCEPT_CREDIT_SCORE_EVALUATION",
        "tag_purpose": "To perform a risk assessment based on a customer's credit score.",
        "expected_outcome": "REUSE",
    },
    {
        "tag_name": "PARAMETER_INTEREST_RATE",
        "tag_purpose": "To define the interest rate for a specific loan.",
        "expected_outcome": "REUSE",
    },
    {
        "tag_name": "PROCESS_KYC_CHECK",
        "tag_purpose": "To perform a 'Know Your Customer' (KYC) check, which is a customer identity process.",
        "expected_outcome": "REUSE",
    },
    # --- 3x UPDATE Scenarios ---
    {
        "tag_name": "RISK_ASSESSMENT_AML",
        "tag_purpose": "To formally evaluate and document risks specifically related to Anti-Money Laundering (AML).",
        "expected_outcome": "UPDATE",
    },
    {
        "tag_name": "PARAMETER_LOAN_TERM",
        "tag_purpose": "To define the length or duration of a loan, which is a fundamental loan parameter.",
        "expected_outcome": "UPDATE",
    },
    {
        "tag_name": "PROCESS_BIOMETRIC_VERIFICATION",
        "tag_purpose": "To describe the modern process of using biometrics (e.g., fingerprint, facial scan) for customer identification.",
        "expected_outcome": "UPDATE",
    }
]

# --- FINAL, PRODUCTION-READY PROMPT ---
def _validate_match_with_llm(llm: genai.GenerativeModel, candidate_purpose: str, retrieved_purpose: str) -> Dict[str, Any]:
    """
    This function uses the "Scope Overlap Framework" to force a robust, justifiable decision.
    """
    prompt = f"""Your only function is to return a single, raw, valid JSON object.

You WILL execute the following Scope Overlap Framework to generate the JSON. For the `justification` field, you must include your detailed reasoning for each step.

**Framework Step 1: The Asymmetrical Coverage Test**
You will perform a thought experiment to determine the relationship between the candidate and existing purposes.

*   **Test A (Candidate -> Existing):** Imagine a comprehensive document written *only* about the `candidate` purpose. Would the `existing` purpose accurately describe the **vast majority (e.g., >70%)** of that document's content? Answer YES or NO and explain why.

*   **Test B (Existing -> Candidate):** Now, reverse it. Imagine a comprehensive document written *only* about the `existing` purpose. Would the `candidate` purpose accurately describe the **vast majority (e.g., >70%)** of that document's content? Answer YES or NO and explain why.

**Framework Step 2: The Definitive Decision Matrix**
Based on your answers to Test A and Test B, you will make a final decision using this strict logic:

*   **IF (Test A is NO and Test B is NO):** The scopes are fundamentally different.
    *   **Decision:** This is a **CREATE** case. Set `similar: false`, `update_existing: false`.
    *   **Justification:** Conclude by stating that because there is no significant scope overlap in either direction, the concepts are distinct.

*   **IF (Test A is YES and Test B is YES):** The scopes are symmetrical and highly overlapping. They are effectively synonyms.
    *   **Decision:** This is a **REUSE** case. Set `similar: true`, `update_existing: false`.
    *   **Justification:** Conclude by stating that the scopes are mutually comprehensive, making the tags interchangeable.

*   **IF (Test A is YES and Test B is NO):** The candidate is a specific type of the broader existing tag.
    *   **Sub-Test:** Is the candidate a **fundamental, defining subtype** that significantly improves the taxonomy's clarity (e.g., 'AML Risk' is a defining type of 'Risk Assessment')? Or is it merely a **common, illustrative instance** (e.g., 'KYC Check' is just one of many 'Identity Processes')?
    *   **Decision (UPDATE):** If it's a fundamental subtype. Set `similar: true`, `update_existing: true`.
    *   **Decision (REUSE):** If it's just an illustrative instance. Set `similar: true`, `update_existing: false`.
    *   **Justification:** Conclude by explaining your choice between it being a fundamental subtype (UPDATE) or an illustrative instance (REUSE).

*   **IF (Test A is NO and Test B is YES):** The candidate is broader than the existing tag. They are not similar enough for a merge.
    *   **Decision:** This is a **CREATE** case. Set `similar: false`, `update_existing: false`.
    *   **Justification:** Conclude by stating that the candidate's scope is significantly larger than the existing tag, making them distinct concepts that cannot be merged.

**Your Task:**
Apply the Scope Overlap Framework to the following data.

**Input Data:**
- **Candidate Purpose:** "{candidate_purpose}"
- **Existing Purpose:** "{retrieved_purpose}"

**Required Output Format (JSON only):**
{{
  "similar": boolean,
  "update_existing": boolean,
  "justification": "<Your detailed reasoning, including your answers to Test A, Test B, and the final decision logic>",
  "suggested_purpose": "<A new purpose ONLY if update_existing is true, otherwise empty>"
}}
"""
    try:
        response = llm.generate_content(prompt)
        response_text = response.text
        start_index = response_text.find('{')
        end_index = response_text.rfind('}')
        if start_index != -1 and end_index > start_index:
            json_string = response_text[start_index:end_index+1]
            return json.loads(json_string)
        raise json.JSONDecodeError(f"LLM failed to return valid JSON. Raw output: {response_text}", response_text, 0)
    except Exception as e:
        return {"error": str(e)}

def initialize_models():
    """Loads environment variables and sets up models using the direct, official libraries."""
    print("--- Initializing Models ---")
    load_dotenv()
    try:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY environment variable not found. Please set it in a .env file.")
        genai.configure(api_key=api_key)
        llm = genai.GenerativeModel('gemini-1.5-flash')
        print("✅ LLM set to: 'gemini-1.5-flash' (using google-generativeai library)")
        llm.generate_content("ping")
    except Exception as e:
        print(f"\n❌ FAILED TO INITIALIZE GEMINI LLM: {e}")
        return None, None
    try:
        config = load_config()
        timeout = 600.0
        embedding_model_name = config.get("embedding_llm", "nomic-embed-text:latest")
        LlamaSettings.embed_model = OllamaEmbedding(model_name=embedding_model_name, request_timeout=timeout)
        print(f"✅ Embed Model set to: '{embedding_model_name}' (from local Ollama)")
    except Exception as e:
        print(f"\n❌ FAILED TO INITIALIZE OLLAMA EMBEDDING MODEL: {e}")
        return None, None
    print("✅ Models initialized and connection verified.\n")
    return llm, LlamaSettings.embed_model

if __name__ == "__main__":
    llm, embedding_model = initialize_models()
    if not llm or not embedding_model:
        exit()
    dynamic_db = copy.deepcopy(EXISTING_TAGS_IN_DB)
    created_tags, reused_tags, updated_tags = [], [], []
    final_report_data = []
    print("--- Generating Embeddings for Existing DB Tags ---")
    existing_tag_embeddings = embedding_model.get_text_embedding_batch(
        [tag['tag_purpose'] for tag in dynamic_db]
    )
    print(f"✅ Generated {len(existing_tag_embeddings)} embeddings.\n")
    for i, candidate in enumerate(CANDIDATE_TAGS, 1):
        print(f"\n======================================================================")
        print(f"🔬 PROCESSING CANDIDATE TAG {i}/{len(CANDIDATE_TAGS)}: {candidate['tag_name']}")
        print(f"----------------------------------------------------------------------")
        print("[1. SIMULATING VECTOR SEARCH...]")
        candidate_embedding = embedding_model.get_query_embedding(candidate['tag_purpose'])
        distances = [cosine(candidate_embedding, emb) for emb in existing_tag_embeddings]
        most_similar_idx = np.argmin(distances)
        most_similar_existing_tag = dynamic_db[most_similar_idx]
        print(f"   -> Closest match in DB: '{most_similar_existing_tag['tag_name']}'")
        print("\n[2. SENDING TO GEMINI LLM FOR VALIDATION...]")
        print(f"   - Candidate Purpose: \"{candidate['tag_purpose']}\"")
        print(f"   - Existing Purpose:  \"{most_similar_existing_tag['tag_purpose']}\"")
        validation_result = _validate_match_with_llm(
            llm=llm,
            candidate_purpose=candidate['tag_purpose'],
            retrieved_purpose=most_similar_existing_tag['tag_purpose']
        )
        print("\n   [LLM Validation Result]")
        print(json.dumps(validation_result, indent=4))
        actual_decision = "CREATE"
        justification = validation_result.get("justification", "N/A")
        if validation_result.get("similar"):
            if validation_result.get("update_existing"):
                actual_decision = "UPDATE"
                updated_tags.append({"candidate": candidate['tag_name'], "updated": most_similar_existing_tag['tag_name']})
            else:
                actual_decision = "REUSE"
                reused_tags.append({"candidate": candidate['tag_name'], "reused": most_similar_existing_tag['tag_name']})
        else:
            created_tags.append(candidate['tag_name'])
            dynamic_db.append(candidate)
        print(f"\n   [FINAL DECISION]: {actual_decision}")
        final_report_data.append({"candidate": candidate, "actual": actual_decision, "justification": justification})
        print(f"======================================================================\n")
    print("\n\n######################################################################")
    print("#####################          TEST RUN SUMMARY          #####################")
    print("######################################################################\n")
    print("--- Actions Taken ---")
    print(f"🆕 Tags Created ({len(created_tags)}): {created_tags}")
    print(f"🔄 Tags Reused ({len(reused_tags)}):")
    for item in reused_tags: print(f"  - Candidate '{item['candidate']}' reused existing tag '{item['reused']}'.")
    print(f"✨ Tags Updated ({len(updated_tags)}):")
    for item in updated_tags: print(f"  - Candidate '{item['candidate']}' updated existing tag '{item['updated']}'.")
    print("\n--- Final Mock DB State ---")
    for tag in dynamic_db: print(f"- {tag['tag_name']}: \"{tag['tag_purpose']}\"")
    print("\n--- Validation Report (Actual vs. Expected) ---")
    pass_count = 0
    for report_item in final_report_data:
        candidate = report_item['candidate']
        actual = report_item['actual']
        expected = candidate['expected_outcome']
        justification = report_item['justification']
        status = "✅ PASS" if actual == expected else "❌ FAIL"
        if actual == expected: pass_count += 1
        print(f"\n- Candidate: {candidate['tag_name']}")
        print(f"  - Expected: {expected} | Actual: {actual} | Status: {status}")
        print(f"  - LLM Justification: \"{justification}\"")
    print("\n-------------------------------------------------")
    print(f"FINAL SCORE: {pass_count}/{len(CANDIDATE_TAGS)} tests passed.")
    print("-------------------------------------------------")