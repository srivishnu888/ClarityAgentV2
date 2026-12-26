# FILE: debug_inspector.py
# A simple, standalone script to inspect the contents of a ChromaDB collection.

import chromadb

def inspect_database():
    """
    Directly connects to the ChromaDB and prints the raw contents of the
    'clarity_agent_smart_chunks' collection for debugging purposes.
    """
    print("\n" + "="*80)
    print("🕵️  Standalone Database Inspector 🕵️")
    print("="*80)

    try:
        # Connect directly to the persistent database
        db_client = chromadb.PersistentClient(path="./chroma_db_main_rag")
        
        # Get the specific collection
        print("\n[INFO] Accessing collection: 'clarity_agent_smart_chunks'...")
        collection = db_client.get_collection(name="clarity_agent_smart_chunks")
        
    except Exception as e:
        print(f"\n❌ [ERROR] Could not connect to the database or collection.")
        print(f"   Details: {e}")
        print("="*80 + "\n")
        return

    # Fetch the raw data from the collection
    # We include 'metadatas' and 'documents' to see everything of interest.
    data = collection.get(limit=5, include=["metadatas", "documents"])

    if not data or not data['ids']:
        print("\n[INFO] The collection is currently empty.")
        print("="*80 + "\n")
        return

    print(f"\n[INFO] Found {collection.count()} items in the collection. Displaying the first {len(data['ids'])}:\n")

    # Loop through each retrieved item and print its details
    for i, doc_id in enumerate(data['ids']):
        metadata = data['metadatas'][i]
        document = data['documents'][i]

        print(f"--- Item #{i+1} | ID: {doc_id} ---")
        print(f"  📄 Document Text: \"{document[:120].replace('\n', ' ')}...\"")
        
        if not metadata:
            print("  🏷️  Metadata: (None)")
        else:
            print(f"  🏷️  Metadata:")
            # Iterate through the metadata dictionary to show each key, value, and its Python type
            for key, value in metadata.items():
                value_type = type(value).__name__
                print(f"    - Key: '{key}'")
                print(f"      Value: {value}")
                print(f"      Type:  <{value_type}>") # This is the most crucial line for debugging
        print("-" * 80)

    print("\n✅ Inspection complete.")
    print("="*80 + "\n")

if __name__ == "__main__":
    inspect_database()