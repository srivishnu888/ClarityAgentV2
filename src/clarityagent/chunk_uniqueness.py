import json
import chromadb
from collections import defaultdict

# --- CONFIGURATION ---
# The maximum number of chunks an ID can be associated with to be considered 'unique'.
# A threshold of 1 means the ID must be attached to only a single chunk.
# A threshold of 2 means the ID can be attached to one or two chunks.
UNIQUENESS_THRESHOLD = 50

# --- DATABASE SETTINGS ---
DB_PATH = "./chroma_db_main_rag"
COLLECTION_NAME = "clarity_agent_smart_chunks"

def analyze_chunk_uniqueness():
    """
    Analyzes all chunks in the database to find chunks that have unique tags or rules
    associated with them, based on the configured uniqueness threshold.
    """
    print("--- Starting Chunk Uniqueness Analysis ---")
    print(f"Using Uniqueness Threshold: {UNIQUENESS_THRESHOLD}\n")

    # --- Connect to the database ---
    try:
        db_client = chromadb.PersistentClient(path=DB_PATH)
        collection = db_client.get_collection(name=COLLECTION_NAME)
        print(f"✅ Successfully connected to ChromaDB collection: '{COLLECTION_NAME}'")
    except ValueError:
        print(f"❌ ERROR: The collection '{COLLECTION_NAME}' does not exist in the database at '{DB_PATH}'.")
        return
    except Exception as e:
        print(f"❌ ERROR: Could not connect to the database. Details: {e}")
        return

    # --- Fetch all chunks ---
    print("\nFetching all chunks from the database...")
    all_chunks = collection.get(include=["documents", "metadatas"])

    if not all_chunks or not all_chunks['ids']:
        print("ℹ️ The database contains no chunks to analyze. Exiting.")
        return

    print(f"Found a total of {len(all_chunks['ids'])} chunks to analyze.")

    # --- Step 1: Build a frequency map of all tag and rule IDs ---
    print("\n[Step 1/3] Counting the occurrences of every Tag and Rule ID...")
    id_frequency_map = defaultdict(int)
    for metadata in all_chunks['metadatas']:
        try:
            tag_ids = json.loads(metadata.get('tag_ids', '[]'))
            for tag_id in tag_ids:
                id_frequency_map[tag_id] += 1
        except (json.JSONDecodeError, TypeError):
            pass  # Ignore malformed tag metadata

        try:
            rule_ids = json.loads(metadata.get('rule_ids', '[]'))
            for rule_id in rule_ids:
                id_frequency_map[rule_id] += 1
        except (json.JSONDecodeError, TypeError):
            pass  # Ignore malformed rule metadata
    
    print(f"Found {len(id_frequency_map)} unique IDs across all chunks.")

    # --- Step 2: Identify which IDs meet the uniqueness threshold ---
    print(f"\n[Step 2/3] Identifying IDs that appear on {UNIQUENESS_THRESHOLD} or fewer chunks...")
    unique_ids_set = {
        id_str for id_str, count in id_frequency_map.items() 
        if count <= UNIQUENESS_THRESHOLD
    }
    print(f"Identified {len(unique_ids_set)} IDs that meet the uniqueness criteria.")

    # --- Step 3: Go back through chunks and build the final report ---
    print("\n[Step 3/3] Building the final report of chunks with unique IDs...")
    final_report_chunks = []
    for i, doc_id in enumerate(all_chunks['ids']):
        metadata = all_chunks['metadatas'][i]
        document = all_chunks['documents'][i]
        
        chunk_unique_tags = []
        chunk_unique_rules = []

        try:
            tag_ids = json.loads(metadata.get('tag_ids', '[]'))
            chunk_unique_tags = [tag_id for tag_id in tag_ids if tag_id in unique_ids_set]
        except (json.JSONDecodeError, TypeError):
            pass

        try:
            rule_ids = json.loads(metadata.get('rule_ids', '[]'))
            chunk_unique_rules = [rule_id for rule_id in rule_ids if rule_id in unique_ids_set]
        except (json.JSONDecodeError, TypeError):
            pass
        
        # Only add the chunk to the report if it has at least one unique ID
        if chunk_unique_tags or chunk_unique_rules:
            final_report_chunks.append({
                "chunk_text": document,
                "unique_tag_ids": chunk_unique_tags,
                "unique_rule_ids": chunk_unique_rules
            })

    # --- Final Output ---
    summary_message = f"Analysis complete. Found {len(final_report_chunks)} chunks containing IDs that appear on {UNIQUENESS_THRESHOLD} or fewer other chunks."
    
    final_output = {
        "summary": summary_message,
        "unique_chunks": final_report_chunks
    }
    
    print("\n--- ANALYSIS COMPLETE ---")
    print("\nFinal JSON Report:")
    print(json.dumps(final_output, indent=2))


if __name__ == "__main__":
    analyze_chunk_uniqueness()