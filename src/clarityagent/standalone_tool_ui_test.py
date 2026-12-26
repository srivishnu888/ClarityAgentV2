# FILE: standalone_tool_ui_test.py

import streamlit as st
import queue
import threading
import time
import yaml
import json
import os
import shutil
import traceback
import pandas as pd
from pydantic import BaseModel
from unittest.mock import patch

# --- Project Imports ---
from clarityagent.tools.tag_management_tool import TagManagementTool
from clarityagent.models.models import SourcedTag
from clarityagent.logger import UILogger
from llama_index.core import Settings as LlamaSettings
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
import chromadb
from chromadb.config import Settings as ChromaSettings

st.set_page_config(layout="wide", page_title="ClarityAgent Tool Test")

# --- UI elements ---
LOG_COLORS = { "PLAN": "#007bff", "OUTPUT": "#22a36f", "NOTE": "#6c757d", "ERROR": "#dc3545" }
LOADING_ANIMATION_CSS = """
<style>
    .loading-dots { display: flex; justify-content: center; align-items: center; margin-top: 15px; margin-bottom: 10px; }
    .loading-dots span { display: inline-block; width: 8px; height: 8px; background-color: #6c757d; border-radius: 50%; animation: jump 1.5s infinite; margin: 0 3px; }
    .loading-dots span:nth-child(2) { animation-delay: 0.2s; }
    .loading-dots span:nth-child(3) { animation-delay: 0.4s; }
    @keyframes jump { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(-10px); } }
</style>
"""

def mock_load_config():
    """Provides a consistent config for the test run."""
    return {"summarization_llm": "cogito:3b"}

@st.cache_resource
def initialize_db_client():
    """Creates a ChromaDB client that is cached for the entire app session."""
    chroma_settings = ChromaSettings(is_persistent=True, persist_directory="./chroma_db", allow_reset=True)
    client = chromadb.Client(settings=chroma_settings)
    return client

def run_full_test_sequence(db_client):
    """Orchestrates the entire test sequence in the background."""
    ui_logger = UILogger()
    try:
        # --- Stage 1: Warm-up Models (if not already hot) ---
        if 'models_warmed_up' not in st.session_state or not st.session_state.models_warmed_up:
            config, timeout = mock_load_config(), 600.0
            llm_model, embedding_model_name = config.get("summarization_llm"), "nomic-embed-text:latest"
            
            ui_logger.log(('NOTE', f"Warming up Embedding Model ({embedding_model_name})...", "Model Warm-up"))
            LlamaSettings.embed_model = OllamaEmbedding(model_name=embedding_model_name, request_timeout=timeout)
            LlamaSettings.embed_model.get_text_embedding("Warm-up")
            ui_logger.log(('NOTE', "✅ Embedding Model is hot.", "Model Warm-up"))

            ui_logger.log(('NOTE', f"Warming up Language Model ({llm_model})...", "Model Warm-up"))
            LlamaSettings.llm = Ollama(model=llm_model, request_timeout=timeout)
            LlamaSettings.llm.complete("Ping")
            ui_logger.log(('NOTE', "✅ LLM is hot.", "Model Warm-up"))
            st.session_state.models_warmed_up = True
        
        # --- Stage 2: Run the Tool Test ---
        mock_tag_data = [
            SourcedTag(tag_name="LOB_HomeLoans", tag_purpose="Pertains to loans for residential, commercial real estate and bank loans.", source="Doc A", justification="Mentions mortgages."),
            SourcedTag(tag_name="Mortgage_Products", tag_purpose="Relates to financial products for purchasing homes flats, and appratments.", source="Doc B", justification="About home purchasing."),
            SourcedTag(tag_name="TYPE_RegulatoryFiling", tag_purpose="Now, A document for regulatory compliance that has difference with compliance and regulatory.", source="Doc C", justification="Compliance document."),
        ]
        
        with patch('clarityagent.tools.tag_management_tool.load_config', side_effect=mock_load_config):
            tool = TagManagementTool(ui_logger=ui_logger, db_client=db_client)
            # This line now correctly calls model_dump(), which the fixed _run method can handle.
            result = tool._run(tags=[tag.model_dump() for tag in mock_tag_data])
            st.session_state.last_run_state = result
    except Exception:
        ui_logger.log(('ERROR', f"An exception occurred: {traceback.format_exc()}", "Test Harness"))
    finally:
        ui_logger.log(('NOTE', "Test run complete.", "Test Harness"))
        UILogger().get_queue().put(None)
        st.session_state.flow_running = False

def run_test_ui():
    st.title("🔬 Standalone Test: Tag Management Tool")
    st.markdown(LOADING_ANIMATION_CSS, unsafe_allow_html=True)

    # Initialize state and DB client
    for key, default in [('flow_running', False), ('log_entries', []), ('last_run_state', None)]:
        if key not in st.session_state: st.session_state[key] = default
    db_client = initialize_db_client()

    col1, col2 = st.columns([1, 1.5])
    with col1:
        st.subheader("Test Execution")
        if not st.session_state.flow_running:
            st.info("Click to run the tool. The database will persist between runs.")
            if st.button("Run Tool Test"):
                st.session_state.flow_running = True
                st.session_state.log_entries = []
                st.session_state.last_run_state = None
                UILogger().start_session()
                thread = threading.Thread(target=run_full_test_sequence, args=(db_client,))
                thread.start()
                st.rerun()
        else:
            st.warning("Test in progress... Check the audit trail.")

        st.subheader("Final Tool Output")
        with st.container(border=True, height=200):
            if st.session_state.last_run_state: st.json(st.session_state.last_run_state)
            else: st.info("Output will appear here after the run.")

        st.subheader("Database Control")
        if st.button("Manually Reset Database", type="primary"):
            try:
                db_client.reset()
                st.session_state.log_entries = []
                st.session_state.last_run_state = None
                st.toast("Database has been wiped clean!", icon="✅")
                time.sleep(1)
                st.rerun()
            except Exception as e:
                st.error(f"Failed to reset DB: {e}")

        if st.button("Show Current DB Content"):
            collection = db_client.get_or_create_collection("master_tags")
            data = collection.get(include=["metadatas", "documents"])
            if not data['ids']: 
                st.warning("Database collection is empty.")
            else: 
                df = pd.DataFrame({
                    "ID": data['ids'],
                    "Tag Name": [m.get('tag_name') for m in data['metadatas']],
                    "Purpose": data['documents'],
                    "Created At": [m.get('created_at') for m in data['metadatas']]
                }).sort_values(by="Created At", ascending=False)
                st.dataframe(df)
    
    with col2:
        st.subheader("Live Audit Trail")
        log_container = st.container(height=600, border=True)
        with log_container:
            for log_type, content, title in st.session_state.log_entries:
                color, icon = LOG_COLORS.get(log_type, "#333333"), "ℹ️"
                if log_type == "PLAN": icon = "📝"
                elif log_type == "OUTPUT": icon = "✅"
                elif log_type == "ERROR": icon = "❌"
                st.markdown(f'<strong style="color:{color};">{icon} {title}</strong>', unsafe_allow_html=True)
                if isinstance(content, (dict, list)):
                    st.code(yaml.dump(content, indent=2, sort_keys=False), language='yaml')
                else:
                    st.text(str(content))
            if st.session_state.flow_running:
                st.markdown('<div class="loading-dots"><span></span><span></span><span></span></div>', unsafe_allow_html=True)

    if st.session_state.flow_running:
        try:
            message = UILogger().get_queue().get_nowait()
            if message is None: st.session_state.flow_running = False
            else: st.session_state.log_entries.append(message)
            st.rerun()
        except queue.Empty:
            time.sleep(0.25)
            st.rerun()

if __name__ == "__main__":
    run_test_ui()