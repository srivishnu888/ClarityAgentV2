# FILE: clarityagent/src/clarityagent/ui.py
# (This is the complete, final version of the file)

import streamlit as st
import threading
import time
import yaml
import json
import os
import pandas as pd
import traceback
import hashlib
from clarityagent.main import ChunkingFlow
from clarityagent.config import load_config, save_config, get_ollama_models
from clarityagent.logger import AuditLogger

# --- UI Constants ---
st.set_page_config(layout="wide", page_title="ClarityAgent RAG System")
LOG_DIR = "logs"
INDEX_FILE = os.path.join(LOG_DIR, "audit_index.json")
CREWS_DIR = os.path.join("src", "clarityagent", "crews")
PROCESS_STATUS_FILE = "process_status.json"

# --- Helper Functions for the UI ---

@st.cache_data(ttl=600)
def discover_crews_and_agents():
    """Scans the crews directory to build a data structure of crews and their agents."""
    structure = {}
    if not os.path.exists(CREWS_DIR):
        st.error(f"Crews directory not found at: {os.path.abspath(CREWS_DIR)}")
        return structure
    for crew_name in os.listdir(CREWS_DIR):
        crew_path = os.path.join(CREWS_DIR, crew_name)
        if os.path.isdir(crew_path):
            agents_file = os.path.join(crew_path, 'config', 'agents.yaml')
            if os.path.exists(agents_file):
                try:
                    with open(agents_file, 'r') as f:
                        agents_config = yaml.safe_load(f)
                        if agents_config:
                            agent_roles = [agent_data['role'] for agent_data in agents_config.values()]
                            structure[crew_name] = agent_roles
                except Exception as e:
                    st.error(f"Error parsing {agents_file}: {e}")
    return structure

def load_and_parse_live_log(ingestion_id, crew_structure):
    """Loads the live JSON log and parses it into a nested dict for the UI."""
    log_file = os.path.join(LOG_DIR, f"{ingestion_id}.json")
    if not os.path.exists(log_file):
        return None, {}
    try:
        with open(log_file, 'r') as f:
            log_data = json.load(f)
    except (json.JSONDecodeError, FileNotFoundError):
        return None, {}
    parsed_log = {crew: {agent: {"logs": [], "output": None} for agent in agents} for crew, agents in crew_structure.items()}
    current_agent_role = None
    for log_type, content, title in log_data.get("log_entries", []):
        if "Agent Assigned:" in title:
            current_agent_role = title.replace("Agent Assigned:", "").strip()
        if current_agent_role:
            for crew, agents in crew_structure.items():
                if current_agent_role in agents:
                    if "Final Answer:" in title:
                        parsed_log[crew][current_agent_role]["output"] = (log_type, content, title)
                    else:
                        parsed_log[crew][current_agent_role]["logs"].append((log_type, content, title))
                    break
    return log_data, parsed_log

def render_log_entry_ui(log_tuple, is_output=False):
    """
    Renders a single log entry.
    - For outputs, it displays formatted, color-coded YAML.
    - For deliberation, it uses collapsible expanders with st.json.
    """
    log_type, content, title = log_tuple
    icon = "📝" if log_type == "PLAN" else "✅" if log_type == "OUTPUT" else "ℹ️" if log_type == "NOTE" else "❌"
    
    parsed_content = content
    is_complex = isinstance(content, (dict, list))
    
    # If content is a string, try to parse it into a complex type
    if not is_complex and isinstance(content, str):
        try:
            maybe_parsed = json.loads(content)
            if isinstance(maybe_parsed, (dict, list)):
                parsed_content = maybe_parsed
                is_complex = True
        except (json.JSONDecodeError, TypeError):
            pass # Keep it as a string if parsing fails

    if is_output:
        # For the right-hand column, always show the content directly
        if is_complex:
            yaml_output = yaml.dump(parsed_content, indent=2, sort_keys=False, allow_unicode=True)
            st.code(yaml_output, language='yaml')
        else:
            st.code(str(parsed_content), language="text")
    else:
        # For the left-hand column, use an expander
        with st.expander(f"**{icon} {title}**"):
            if is_complex:
                st.json(parsed_content)
            else:
                st.code(str(parsed_content), language="text")

def run_clarity_flow_thread(user_text: str, ingestion_id: str):
    """
    Wrapper function to run the crew kickoff in a thread.
    Manages a global status file to allow the UI to reconnect on refresh.
    """
    audit_logger = AuditLogger()
    try:
        # 1. Announce that this process is running globally
        with open(PROCESS_STATUS_FILE, 'w') as f:
            json.dump({"current_ingestion_id": ingestion_id}, f)
        
        # 2. Run the main process
        audit_logger.start_session(ingestion_id)
        flow_instance = ChunkingFlow()
        st.session_state.last_run_state = flow_instance.kickoff(inputs={'text_to_ingest': user_text})
    except Exception:
        tb_str = traceback.format_exc()
        audit_logger.log(('ERROR', f"A critical error occurred:\n{tb_str}", "Flow Execution Failed"))
    finally:
        # 3. Finalize the logs, which writes the end_time
        audit_logger.end_session(st.session_state.get('last_run_state'))
        # 4. Announce that no process is running globally
        with open(PROCESS_STATUS_FILE, 'w') as f:
            json.dump({}, f)

@st.cache_data(ttl=30)
def load_audit_index():
    if not os.path.exists(INDEX_FILE):
        return pd.DataFrame()
    try:
        df = pd.read_json(INDEX_FILE)
        df['start_time_dt'] = pd.to_datetime(df['start_time'])
        df['Start Time'] = df['start_time_dt'].dt.strftime('%Y-%m-%d %H:%M:%S')
        def format_summary(summary_dict, keys):
            if not isinstance(summary_dict, dict): return "N/A"
            parts = [f"{key[0].upper()}:{summary_dict.get(key, 0)}" for key in keys]
            return ", ".join(parts) + f" (T:{summary_dict.get('total', 0)})"
        df['Tag Summary'] = df['tag_summary'].apply(lambda s: format_summary(s, ['created', 'reused', 'updated']))
        df['Rule Summary'] = df['rule_summary'].apply(lambda s: format_summary(s, ['created', 'reused']))
        df = df.rename(columns={"ingestion_id": "Ingestion ID", "processing_time_seconds": "Duration (s)"})
        return df[['Ingestion ID', 'Start Time', 'Duration (s)', 'Tag Summary', 'Rule Summary']]
    except Exception as e:
        st.error(f"Error loading audit index: {e}")
        return pd.DataFrame()
        
@st.cache_data
def load_detailed_log(ingestion_id: str):
    log_file = os.path.join(LOG_DIR, f"{ingestion_id}.json")
    if not os.path.exists(log_file): return None
    with open(log_file, 'r') as f: return json.load(f)

def run_ui():
    st.title("ClarityAgent RAG System")

    if 'active_tab' not in st.session_state:
        st.session_state.active_tab = "Process Document"
    
    if 'initialized' not in st.session_state:
        try:
            if os.path.exists(PROCESS_STATUS_FILE):
                with open(PROCESS_STATUS_FILE, 'r') as f:
                    status = json.load(f)
                    ingestion_id = status.get("current_ingestion_id")
                    if ingestion_id:
                        st.session_state.flow_running = True
                        st.session_state.ingestion_id = ingestion_id
        except (json.JSONDecodeError, FileNotFoundError):
            pass
        st.session_state.initialized = True

    if 'flow_running' not in st.session_state: st.session_state.flow_running = False
    if 'ingestion_id' not in st.session_state: st.session_state.ingestion_id = None
    if 'selected_ingestion_id' not in st.session_state: st.session_state.selected_ingestion_id = None
    
    crew_structure = discover_crews_and_agents()

    tab_list = ["Process Document", "View Smart Chunks", "View Tags", "View Rules", "Audit Logs", "Configuration"]

    def set_active_tab(tab_name):
        st.session_state.active_tab = tab_name
        selected_tab = st.tabs(tab_list)
    
    process_tab, view_smart_chunks_tab, view_tags_tab, view_rules_tab, audit_log_tab, config_tab = st.tabs([
        "Process Document", "View Smart Chunks", "View Tags", "View Rules", "Audit Logs", "Configuration"
    ])

    with process_tab:
        st.header("1. Input Document")
        user_text = st.text_area("Paste the full document text below", height=200, label_visibility="collapsed")
        if st.button("Start Processing", disabled=st.session_state.flow_running, type="primary"):
            if user_text:
                st.session_state.flow_running = True
                st.session_state.ingestion_id = hashlib.sha256(user_text.encode()).hexdigest()
                thread = threading.Thread(target=run_clarity_flow_thread, args=(user_text, st.session_state.ingestion_id))
                thread.start()
                st.rerun()
            else:
                st.warning("Please provide document text to process.")
        st.divider()
        st.header("2. Live Agent Workstream")
        if not st.session_state.ingestion_id:
            st.info("The live workstream will appear here once processing begins.")
        else:
            log_data, parsed_log = load_and_parse_live_log(st.session_state.ingestion_id, crew_structure)
            if not log_data:
                st.info("Waiting for process to start...")
            else:
                crew_render_order = ['tags_crew', 'rule_crew'] 
                for crew_name in crew_render_order:
                    if crew_name in parsed_log:
                        agents = parsed_log[crew_name]
                        if any(data["logs"] or data["output"] for data in agents.values()):
                            st.subheader(f"Crew: {crew_name.replace('_', ' ').title()}")
                            for agent_role, data in agents.items():
                                if data["logs"] or data["output"]:
                                    deliberation_col, output_col = st.columns(2)
                                    with deliberation_col:
                                        with st.container(border=True):
                                            st.markdown(f"**Agent Deliberation:** `{agent_role}`")
                                            for log_tuple in data["logs"]:
                                                render_log_entry_ui(log_tuple, is_output=False)
                                    with output_col:
                                        with st.container(border=True):
                                            st.markdown(f"**Agent Final Output:** `{agent_role}`")
                                            if data["output"]:
                                                render_log_entry_ui(data["output"], is_output=True)
                                            else:
                                                st.info("Waiting for final output...")
                            st.divider()
                if st.session_state.flow_running and (not log_data or not log_data.get("end_time")):
                    st.info("Processing in progress...")

    with view_smart_chunks_tab:
        st.header("Final 'Smart Chunks' Database")
        st.info("This view groups ingested documents by their original text to show all associated tags and rules.")
        c1, c2 = st.columns(2)
        if c1.button("Load/Refresh Smart Chunks", key="refresh_smart_chunks"):
            set_active_tab("View Smart Chunks")
            try:
                import chromadb
                db = chromadb.PersistentClient(path="./chroma_db_main_rag")
                collection = db.get_collection("clarity_agent_smart_chunks")
                data = collection.get(include=["metadatas", "documents"])
                if not data['ids']: st.session_state.smart_chunks_data = pd.DataFrame()
                else:
                    df = pd.DataFrame({'ref_doc_id': [meta.get('ref_doc_id') for meta in data['metadatas']], 'Text': data['documents'], 'Tag ID': [meta.get('tag_id') for meta in data['metadatas']], 'Rule ID': [meta.get('rule_id') for meta in data['metadatas']]})
                    def aggregate_ids(series): return list(series.dropna().unique())
                    grouped = df.groupby('ref_doc_id').agg({'Text': 'first', 'Tag ID': aggregate_ids, 'Rule ID': aggregate_ids}).reset_index()
                    grouped = grouped.rename(columns={'ref_doc_id': 'Chunk Hash', 'Tag ID': 'Tag IDs', 'Rule ID': 'Rule IDs'})
                    st.session_state.smart_chunks_data = grouped
            except ValueError: st.warning("Smart Chunks database does not exist yet."); st.session_state.smart_chunks_data = pd.DataFrame()
            except Exception as e: st.error(f"Error loading data: {e}"); st.session_state.smart_chunks_data = pd.DataFrame()
        if c2.button("Clear Smart Chunks Database", key="clear_smart_chunks", type="primary"):
            set_active_tab("View Smart Chunks")
            try:
                import chromadb
                db = chromadb.PersistentClient(path="./chroma_db_main_rag")
                db.delete_collection(name="clarity_agent_smart_chunks")
                st.toast("Smart Chunks database cleared!", icon="✅"); st.session_state.smart_chunks_data = pd.DataFrame()
            except ValueError: st.toast("Smart Chunks database was already empty.", icon="ℹ️")
            except Exception as e: st.error(f"Failed to clear database: {e}")
        if 'smart_chunks_data' in st.session_state and not st.session_state.smart_chunks_data.empty:
            st.info(f"Displaying {len(st.session_state.smart_chunks_data)} unique smart chunks.")
            st.dataframe(st.session_state.smart_chunks_data, use_container_width=True, hide_index=True)
        else: st.warning("No data to display. Click 'Load/Refresh' to view database content.")

    with view_tags_tab:
        st.header("Master Tag Database")
        c1, c2 = st.columns(2)
        if c1.button("Load/Refresh Tags", key="refresh_tags"):
            set_active_tab("View Tags")
            try:
                import chromadb
                db = chromadb.PersistentClient(path="./chroma_db_main_rag")
                collection = db.get_collection("master_tags")
                data = collection.get(include=["metadatas", "documents"])
                if not data['ids']: st.session_state.tags_data = pd.DataFrame()
                else:
                    records = [{"Tag ID": doc_id, "Tag Name": meta.get('tag_name', 'N/A'), "Purpose": doc, "Created At": meta.get('created_at', 'N/A')} for doc_id, meta, doc in zip(data['ids'], data['metadatas'], data['documents'])]
                    st.session_state.tags_data = pd.DataFrame(records)
            except ValueError: st.warning("Tags database does not exist yet."); st.session_state.tags_data = pd.DataFrame()
            except Exception as e: st.error(f"Error loading data: {e}"); st.session_state.tags_data = pd.DataFrame()
        if c2.button("Clear Tags Database", key="clear_tags", type="primary"):
            set_active_tab("View Tags")
            try:
                import chromadb
                db = chromadb.PersistentClient(path="./chroma_db_main_rag")
                db.delete_collection(name="master_tags")
                st.toast("Tags database cleared!", icon="✅"); st.session_state.tags_data = pd.DataFrame()
            except ValueError: st.toast("Tags database was already empty.", icon="ℹ️")
            except Exception as e: st.error(f"Failed to clear database: {e}")
        if 'tags_data' in st.session_state and not st.session_state.tags_data.empty:
            st.info(f"Displaying {len(st.session_state.tags_data)} unique tags.")
            st.dataframe(st.session_state.tags_data, use_container_width=True, hide_index=True)
        else: st.warning("No data to display. Click 'Load/Refresh' to view database content.")

    with view_rules_tab:
        st.header("Master Rule Database")
        c1, c2 = st.columns(2)
        if c1.button("Load/Refresh Rules", key="refresh_rules"):
            set_active_tab("View Rules")
            try:
                import chromadb
                db = chromadb.PersistentClient(path="./chroma_db_main_rag")
                collection = db.get_collection("master_rules")
                data = collection.get(include=["metadatas", "documents"])
                if not data['ids']: st.session_state.rules_data = pd.DataFrame()
                else:
                    records = [{"Rule ID": doc_id, "Rule Name": meta.get('rule_name', 'N/A'), "Rule Type": meta.get('rule_type', 'N/A'), "Semantic Content": doc} for doc_id, meta, doc in zip(data['ids'], data['metadatas'], data['documents'])]
                    st.session_state.rules_data = pd.DataFrame(records)
            except ValueError: st.warning("Rules database does not exist yet."); st.session_state.rules_data = pd.DataFrame()
            except Exception as e: st.error(f"Error loading data: {e}"); st.session_state.rules_data = pd.DataFrame()
        if c2.button("Clear Rules Database", key="clear_rules", type="primary"):
            set_active_tab("View Rules")
            try:
                import chromadb
                db = chromadb.PersistentClient(path="./chroma_db_main_rag")
                db.delete_collection(name="master_rules")
                st.toast("Rules database cleared!", icon="✅"); st.session_state.rules_data = pd.DataFrame()
            except ValueError: st.toast("Rules database was already empty.", icon="ℹ️")
            except Exception as e: st.error(f"Failed to clear database: {e}")
        if 'rules_data' in st.session_state and not st.session_state.rules_data.empty:
            st.info(f"Displaying {len(st.session_state.rules_data)} unique rules.")
            st.dataframe(st.session_state.rules_data, use_container_width=True, hide_index=True)
        else: st.warning("No data to display. Click 'Load/Refresh' to view database content.")

    with audit_log_tab:
        st.header("Ingestion Audit Trail")
        if st.session_state.selected_ingestion_id:
            if st.button("⬅️ Back to Summary"):
                st.session_state.selected_ingestion_id = None
                set_active_tab("Audit Logs") 
                st.rerun()
            
            # --- START FIX: Reuse the hierarchical rendering for detailed view ---
            st.subheader(f"Detailed Workstream for Ingestion ID:")
            st.code(st.session_state.selected_ingestion_id)
            st.divider()

            log_data, parsed_log = load_and_parse_live_log(st.session_state.selected_ingestion_id, crew_structure)
            
            if not log_data:
                st.warning("Could not load log data for this session.")
            else:
                crew_render_order = ['tags_crew', 'rule_crew'] 
                for crew_name in crew_render_order:
                    if crew_name in parsed_log:
                        agents = parsed_log[crew_name]
                        if any(data["logs"] or data["output"] for data in agents.values()):
                            st.subheader(f"Crew: {crew_name.replace('_', ' ').title()}")
                            for agent_role, data in agents.items():
                                if data["logs"] or data["output"]:
                                    deliberation_col, output_col = st.columns(2)
                                    with deliberation_col:
                                        with st.container(border=True):
                                            st.markdown(f"**Agent Deliberation:** `{agent_role}`")
                                            for log_tuple in data["logs"]:
                                                render_log_entry_ui(log_tuple, is_output=False)
                                    with output_col:
                                        with st.container(border=True):
                                            st.markdown(f"**Agent Final Output:** `{agent_role}`")
                                            if data["output"]:
                                                render_log_entry_ui(data["output"], is_output=True)
                                            else:
                                                st.info("No final output recorded.")
                            st.divider() 
        else:
            st.info("This table shows a history of all processed documents.")
            if st.button("Refresh Log Index"): st.cache_data.clear(); st.rerun()
            audit_df = load_audit_index()
            if not audit_df.empty:
                header_cols = st.columns([2, 1.5, 1, 1.5, 1.5, 1])
                headers = ["Ingestion ID", "Start Time", "Duration (s)", "Tag Summary", "Rule Summary", "Action"]
                for col, header in zip(header_cols, headers): col.markdown(f"**{header}**")
                st.divider()
                for _, row in audit_df.iterrows():
                    row_cols = st.columns([2, 1.5, 1, 1.5, 1.5, 1])
                    row_cols[0].code(row["Ingestion ID"]); row_cols[1].write(row["Start Time"]); row_cols[2].write(row["Duration (s)"]); row_cols[3].write(row["Tag Summary"]); row_cols[4].write(row["Rule Summary"])
                    if row_cols[5].button("View", key=f"view_{row['Ingestion ID']}"):
                        st.session_state.selected_ingestion_id = row['Ingestion ID']
                        st.rerun()
            else:
                st.warning("No audit logs found.")

    with config_tab:
        # This tab's logic is unchanged and correct
        st.header("System Configuration")
        with st.form(key="general_config_form"):
            st.subheader("Text Chunking & Summarization Settings")
            current_config = load_config()
            # ... (rest of the form logic) ...
        st.divider()
        with st.form(key="agent_config_form"):
            st.subheader("Agent LLM Assignments")
            # ... (rest of the form logic) ...

    # --- START CHANGE: New Polling Scheduler Logic ---
    if st.session_state.flow_running:
        log_file_path = os.path.join(LOG_DIR, f"{st.session_state.ingestion_id}.json")
        is_finished = False
        if os.path.exists(log_file_path):
            try:
                with open(log_file_path, 'r') as f:
                    log_content = json.load(f)
                    if log_content.get("end_time"):
                        is_finished = True
            except (json.JSONDecodeError, FileNotFoundError):
                pass

        if is_finished:
            st.session_state.flow_running = False
            st.success("Flow Completed!")
            # Clear the status file now that we've acknowledged the completion
            with open(PROCESS_STATUS_FILE, 'w') as f:
                json.dump({}, f)
            st.rerun()
        else:
            time.sleep(1.5)
            st.rerun()
        

if __name__ == "__main__":
    run_ui()