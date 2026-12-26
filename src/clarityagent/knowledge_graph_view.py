import streamlit as st
import chromadb
import json
import os
from pyvis.network import Network
import pandas as pd

# Define a temporary path for the HTML file
GRAPH_HTML_PATH = "knowledge_graph.html"

@st.cache_data(ttl=3600)
def get_graph_data():
    """Fetches all necessary data from ChromaDB and caches it."""
    db = chromadb.PersistentClient(path="./chroma_db_main_rag")
    chunks_collection = db.get_collection("clarity_agent_smart_chunks")
    tags_collection = db.get_collection("master_tags")
    rules_collection = db.get_collection("master_rules")

    chunks_data = chunks_collection.get(include=["metadatas"])
    tags_data = tags_collection.get(include=["metadatas", "documents"])
    rules_data = rules_collection.get(include=["metadatas"])
    
    return chunks_data, tags_data, rules_data

def _generate_graph_html(chunks_data, tags_data, rules_data, layout, filter_id):
    """
    Builds and saves the graph HTML based on UI controls for layout and filtering.
    """
    if not chunks_data or not chunks_data['ids']:
        st.warning("No chunks found in the database to build a graph.")
        return None

    tags_map = {tags_data['ids'][i]: {"name": meta.get('tag_name', 'Unnamed Tag'), "purpose": doc} for i, (meta, doc) in enumerate(zip(tags_data['metadatas'], tags_data['documents']))}
    rules_map = {rules_data['ids'][i]: {"name": meta.get('rule_name', 'Unnamed Rule'), "type": meta.get('rule_type', 'N/A')} for i, meta in enumerate(rules_data['metadatas'])}
    
    relevant_chunks = set()
    if filter_id:
        for i, chunk_id in enumerate(chunks_data['ids']):
            meta = chunks_data['metadatas'][i]
            try:
                chunk_tag_ids = json.loads(meta.get('tag_ids', '[]'))
                chunk_rule_ids = json.loads(meta.get('rule_ids', '[]'))
                if filter_id in chunk_tag_ids or filter_id in chunk_rule_ids:
                    relevant_chunks.add(chunk_id)
            except (json.JSONDecodeError, TypeError):
                continue

    net = Network(height="800px", width="100%", bgcolor="#222222", font_color="white", notebook=True, cdn_resources='in_line')
    added_nodes = set()
    node_degrees = {}
    
    for i, chunk_id in enumerate(chunks_data['ids']):
        if filter_id and chunk_id not in relevant_chunks:
            continue
            
        meta = chunks_data['metadatas'][i]
        
        if chunk_id not in added_nodes:
            net.add_node(chunk_id, label=f"Chunk\n{chunk_id[:6]}...", shape="circle", color="#007bff", title=f"Chunk ID: {chunk_id}")
            added_nodes.add(chunk_id)
        node_degrees[chunk_id] = node_degrees.get(chunk_id, 0)

        try:
            chunk_tag_ids = json.loads(meta.get('tag_ids', '[]'))
            for tag_id in chunk_tag_ids:
                if tag_id in tags_map:
                    if filter_id and tag_id != filter_id:
                        continue
                    if tag_id not in added_nodes:
                        net.add_node(tag_id, label=tags_map[tag_id]['name'], shape="box", color="#ff8c00", title=f"Purpose: {tags_map[tag_id]['purpose']}")
                        added_nodes.add(tag_id)
                    net.add_edge(chunk_id, tag_id)
                    node_degrees[tag_id] = node_degrees.get(tag_id, 0) + 1
                    node_degrees[chunk_id] += 1
        except (json.JSONDecodeError, TypeError): pass

        try:
            chunk_rule_ids = json.loads(meta.get('rule_ids', '[]'))
            for rule_id in chunk_rule_ids:
                if rule_id in rules_map:
                    if filter_id and rule_id != filter_id:
                        continue
                    if rule_id not in added_nodes:
                        net.add_node(rule_id, label=rules_map[rule_id]['name'], shape="box", color="#dc3545", title=f"Type: {rules_map[rule_id]['type']}")
                        added_nodes.add(rule_id)
                    net.add_edge(chunk_id, rule_id)
                    node_degrees[rule_id] = node_degrees.get(rule_id, 0) + 1
                    node_degrees[chunk_id] += 1
        except (json.JSONDecodeError, TypeError): pass

    for node in net.nodes:
        degree = node_degrees.get(node["id"], 1)
        node["size"] = min(10 + degree * 2, 40)

    if layout == 'Hierarchical':
        net.hrepulsion(node_distance=300, spring_length=250)
    else: 
        net.show_buttons(filter_=['physics'])

    try:
        html_content = net.generate_html()
        with open(GRAPH_HTML_PATH, "w", encoding="utf-8") as f:
            f.write(html_content)
        return GRAPH_HTML_PATH
    except Exception as e:
        st.error(f"Failed to save the graph HTML file. Error: {e}")
        return None


def render_knowledge_graph_tab():
    st.header("Knowledge Graph Visualizer")
    st.info("This interactive graph shows the relationships between chunks, tags, and rules. Change the layout or select a filter from the sidebar to automatically regenerate the graph.")

    try:
        chunks_data, tags_data, rules_data = get_graph_data()
    except Exception as e:
        st.error(f"Failed to connect to ChromaDB. Please ensure it is running and collections exist. Error: {e}")
        return

    # --- UI Controls in a sidebar ---
    with st.sidebar:
        st.subheader("Graph Controls")
        
        layout_option = st.selectbox("Layout Type", ["Force-Directed", "Hierarchical"])

        tag_options = {info['name']: tag_id for tag_id, info in {tags_data['ids'][i]: {"name": meta.get('tag_name', f"Unnamed Tag {i}")} for i, meta in enumerate(tags_data['metadatas'])}.items()}
        rule_options = {info['name']: rule_id for rule_id, info in {rules_data['ids'][i]: {"name": meta.get('rule_name', f"Unnamed Rule {i}")} for i, meta in enumerate(rules_data['metadatas'])}.items()}
        
        filter_options = {"Show All": None}
        filter_options.update(tag_options)
        filter_options.update(rule_options)
        
        selected_filter_name = st.selectbox("Filter by Tag or Rule", options=sorted(filter_options.keys()))
        selected_filter_id = filter_options[selected_filter_name]

    # --- START: NEW AUTOMATIC GENERATION LOGIC ---
    # The graph is now generated on every script run if the controls change.
    # Streamlit's caching prevents re-running the data fetch unnecessarily.
    with st.spinner("Building graph..."):
        graph_html_file = _generate_graph_html(chunks_data, tags_data, rules_data, layout_option, selected_filter_id)
        
        graph_html = None
        if graph_html_file and os.path.exists(graph_html_file):
            with open(graph_html_file, 'r', encoding='utf-8') as f:
                graph_html = f.read()
            os.remove(graph_html_file)

    if graph_html:
        st.components.v1.html(graph_html, height=800, scrolling=True)
    else:
        st.markdown("Select your desired layout and filters to generate the graph.")
    # --- END: NEW AUTOMATIC GENERATION LOGIC ---