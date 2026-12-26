# File: clarityagent/test_tag_tool.py

import streamlit as st
import queue
import threading
import time
import yaml
import pandas as pd
import chromadb
from typing import List, Dict, Any

from clarityagent.tools.tag_management_tool import TagManagementTool
from clarityagent.models.models import SourcedTag
from clarityagent.logger import UILogger
from clarityagent.config import load_config

st.set_page_config(layout="wide", page_title="Tag Tool Testbed")

# --- Mock Data Definitions (Unchanged) ---
BASE_DATA: List[Dict[str, Any]] = [
    SourcedTag(tag_name="Finance_HomeLoans", tag_purpose="Pertains to loans for residential property and mortgages.", source="Doc A", justification="Initial data").model_dump(),
    SourcedTag(tag_name="Compliance_Standard", tag_purpose="Relates to adhering to a rule, such as a specification, policy, standard or law.", source="Doc B", justification="Initial data").model_dump()
]
TEST_DATA: List[Dict[str, Any]] = [
    SourcedTag(tag_name="LOB_HomeLoans", tag_purpose="Pertains to loans for residential, commercial real estate and bank loans.", source="Doc A", justification="Mentions mortgages.").model_dump(),
    SourcedTag(tag_name="Mortgage_Products", tag_purpose="Relates to financial products for purchasing homes, flats, and apartments.", source="Doc B", justification="About home purchasing.").model_dump(),
    SourcedTag(tag_name="TYPE_RegulatoryFiling", tag_purpose="A document for regulatory compliance that has difference with compliance and regulatory.", source="Doc C", justification="Compliance document.").model_dump(),
]

# --- UI Configuration (Unchanged) ---
LOG_COLORS = {"PLAN": "#007bff", "OUTPUT": "#22a36f", "NOTE": "#6c757d", "ERROR": "#dc3545"}

def run_test_ui():
    st.title("Tag Management Tool Testbed")
    st.markdown("A dedicated UI to **directly** test the `TagManagementTool` without a CrewAI agent.")

    if 'log_entries' not in st.session_state: st.session_state.log_entries = []
    if 'processing' not in st.session_state: st.session_state.processing = False
    if 'last_run_state' not in st.session_state: st.session_state.last_run_state = None
    if 'db_client' not in st.session_state:
        st.session_state.db_client = chromadb.PersistentClient(path="./chroma_db_tags_test")

    col1, col2 = st.columns(2)

    with col1:
        st.header("Controls")
        
        # --- FIX: Implement a true database reset ---
        if st.button("1. Initialize/Reset Database", help="Deletes all existing tags and populates the DB with fresh base data."):
            with st.spinner("Resetting database..."):
                client = st.session_state.db_client
                
                # Step 1: Explicitly delete the entire collection to ensure a clean slate.
                try:
                    client.delete_collection(name="master_tags")
                    st.toast("Cleared existing tag collection.", icon="🗑️")
                except ValueError:
                    # This happens if the collection didn't exist, which is fine.
                    st.toast("No existing collection to clear. Starting fresh.", icon="✨")
                
                # Step 2: Use the tool to populate the now-guaranteed-to-be-empty DB.
                tool = TagManagementTool(ui_logger=UILogger(), db_client=client)
                tool._run(tags=BASE_DATA)
                
                st.session_state.log_entries = []
                st.success("Database reset and initialized with base data.")
                st.rerun()

        if st.button("2. Run Tool with Test Data", disabled=st.session_state.processing):
            st.session_state.processing = True
            st.session_state.log_entries = []
            UILogger().start_session()

            def task_wrapper(db_client_arg):
                tool = TagManagementTool(ui_logger=UILogger(), db_client=db_client_arg)
                result = tool._run(tags=TEST_DATA)
                st.session_state.last_run_state = result
                UILogger().end_session()

            thread = threading.Thread(
                target=task_wrapper,
                args=(st.session_state.db_client,)
            )
            thread.start()
            st.rerun()
        
        st.divider()
        st.header("Database Viewer")
        if st.button("View Current Tag Database"):
            try:
                # Use get_collection to ensure it exists. Use a try/except for safety.
                collection = st.session_state.db_client.get_collection("master_tags")
                data = collection.get(include=["metadatas", "documents"])
                if not data['ids']:
                    st.warning("Tag database is empty.")
                else:
                    df = pd.DataFrame({'Tag_ID': data['ids'], 'Purpose (Chunk Text)': data['documents'], 'Metadata': [str(m) for m in data['metadatas']]})
                    st.subheader(f"Found {len(df)} Tags")
                    st.dataframe(df, use_container_width=True, hide_index=True)
            except ValueError:
                st.warning("Tag database has not been initialized yet.")
            except Exception as e:
                st.error(f"Could not access database. Error: {e}")

    with col2:
        st.header("Live Audit Trail")
        log_container = st.container(height=600, border=True)
        with log_container:
            for log_type, content, title in st.session_state.log_entries:
                color = LOG_COLORS.get(log_type, "#333333")
                icon = "📝" if log_type == "PLAN" else "✅" if log_type == "OUTPUT" else "ℹ️" if log_type == "NOTE" else "❌"
                st.markdown(f'<strong style="color:{color};">{icon} {title}</strong>', unsafe_allow_html=True)
                if isinstance(content, (dict, list)):
                    st.code(yaml.dump(content, indent=2, sort_keys=False, allow_unicode=True), language='yaml')
                else:
                    st.text(content)
            if st.session_state.processing:
                st.markdown('<div style="text-align: center; color: #6c757d;">Processing...</div>', unsafe_allow_html=True)

    if st.session_state.processing:
        log_queue = UILogger().get_queue()
        has_new_logs = False
        while not log_queue.empty():
            message = log_queue.get_nowait()
            if message is None:
                st.session_state.processing = False
                has_new_logs = True
                break
            if not st.session_state.log_entries or st.session_state.log_entries[-1] != message:
                st.session_state.log_entries.append(message)
                has_new_logs = True
        
        if has_new_logs:
            st.rerun()
        else:
            time.sleep(0.5)
            st.rerun()

if __name__ == "__main__":
    run_test_ui()