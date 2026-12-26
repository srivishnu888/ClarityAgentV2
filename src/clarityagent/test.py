import numpy as np
from scipy.spatial.distance import euclidean, cosine
from llama_index.embeddings.ollama import OllamaEmbedding # Correct import for Ollama
from llama_index.core import Settings # For setting global embedding model, if desired

# --- 1. Initialize Ollama Embedding Model ---
# Make sure your Ollama server is running and 'nomic-embed-text' model is pulled.
# You can pull it using: ollama pull nomic-embed-text
# By default, OllamaEmbedding assumes it's running on http://localhost:11434
# and uses 'llama2' model. We need to specify 'nomic-embed-text'.
ollama_embed_model = OllamaEmbedding(model_name="nomic-embed-text")

# --- (Optional) Set as global embedding model for LlamaIndex ---
# If you want your LlamaIndex QueryEngine to automatically use this
# embedding model, you can set it globally:
# Settings.embed_model = ollama_embed_model

# --- 2. Define your query and retrieved content ---
# Your original query text from the tag purpose
query_text_1 = "Now, A document for regulatory compliance that has difference with compliance and regulatory."
# The content LlamaIndex reported as 'retrieved_purpose' for result_rank 1
retrieved_content_1 = "A document for regulatory compliance."

query_text_2 = "Relates to financial products for purchasing homes flats, and appratments."
retrieved_content_2 = "Relates to financial products for purchasing homes flats, and appratments."

# --- 3. Get Embeddings ---
print("Generating embeddings...")

# OllamaEmbedding automatically handles query vs. document embedding.
# It's good practice to use get_query_embedding for queries and get_text_embedding for documents
# if the model supports specific instruction prefixes. OllamaEmbedding should abstract this.
query_embedding_1 = ollama_embed_model.get_query_embedding(query_text_1)
retrieved_embedding_1 = ollama_embed_model.get_text_embedding(retrieved_content_1)

query_embedding_2 = ollama_embed_model.get_query_embedding(query_text_2)
retrieved_embedding_2 = ollama_embed_model.get_text_embedding(retrieved_content_2)

print("Embeddings generated.")

# --- 4. Calculate Distances Manually ---
# Assuming ChromaDB's default or your setup uses L2 (Euclidean) distance
# for a 0.0 score, we'll calculate both Euclidean and Cosine for insights.

print("\n--- Result Rank 1 Analysis ---")
print(f"Query 1: '{query_text_1}'")
print(f"Retrieved Content 1: '{retrieved_content_1}'")

euclidean_dist_1 = euclidean(query_embedding_1, retrieved_embedding_1)
cosine_sim_1 = 1 - cosine(query_embedding_1, retrieved_embedding_1) # 1 - cosine distance

print(f"Manual Euclidean Distance 1: {euclidean_dist_1:.8f}") # More precision
print(f"Manual Cosine Similarity 1: {cosine_sim_1:.8f}")
# Check for near-exact identity using a tolerance
print(f"Are embeddings for result 1 nearly identical (Euclidean)? {np.isclose(euclidean_dist_1, 0.0, atol=1e-7)}")
print(f"Are embeddings for result 1 nearly identical (Cosine Sim)? {np.isclose(cosine_sim_1, 1.0, atol=1e-7)}")


print("\n--- Result Rank 2 Analysis ---")
print(f"Query 2: '{query_text_2}'")
print(f"Retrieved Content 2: '{retrieved_content_2}'")

euclidean_dist_2 = euclidean(query_embedding_2, retrieved_embedding_2)
cosine_sim_2 = 1 - cosine(query_embedding_2, retrieved_embedding_2)

print(f"Manual Euclidean Distance 2: {euclidean_dist_2:.8f}")
print(f"Manual Cosine Similarity 2: {cosine_sim_2:.8f}")
print(f"Are embeddings for result 2 nearly identical (Euclidean)? {np.isclose(euclidean_dist_2, 0.0, atol=1e-7)}")
print(f"Are embeddings for result 2 nearly identical (Cosine Sim)? {np.isclose(cosine_sim_2, 1.0, atol=1e-7)}")


# --- Additional Debugging Consideration ---
# If your ChromaDB is set to use cosine distance, then a score of 0.0
# would mean *maximal dissimilarity*. If it's returning 0.0 for cosine,
# that's a problem. For L2, 0.0 means perfect match. Your LlamaIndex output
# "distance_score" implies L2 where 0 is perfect.

# It's important to be sure what ChromaDB's actual distance function is.
# When you initialize your ChromaVectorStore:
# vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
# The collection itself should define its space (L2, cosine, etc.)
# e.g., client.get_or_create_collection("my_collection", metadata={"hnsw:space": "l2"})