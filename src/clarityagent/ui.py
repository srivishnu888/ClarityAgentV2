import streamlit as st
import threading
import time
import yaml
import json
import os
import pandas as pd
import traceback
import hashlib
import chromadb
from clarityagent.main import ChunkingFlow
from clarityagent.config import load_config, save_config, get_ollama_models
from clarityagent.knowledge_graph_view import render_knowledge_graph_tab
from clarityagent.logger import AuditLogger
from streamlit_option_menu import option_menu

from clarityagent.retrieval_ui_logic import render_retrieval_tab
from clarityagent.ui_utils import (
    discover_crews_and_agents,
    load_and_parse_live_log,
    render_log_entry_ui,
    LOG_DIR,
    CREWS_DIR
)

# --- UI Constants ---
st.set_page_config(layout="wide", page_title="ClarityAgent RAG System")
INDEX_FILE = os.path.join(LOG_DIR, "audit_index.json")
PROCESS_STATUS_FILE = "process_status.json"

def delete_chunk_from_db(chunk_id: str):
    """Connects to ChromaDB and deletes a single chunk by its ID."""
    try:
        db = chromadb.PersistentClient(path="./chroma_db_main_rag")
        collection = db.get_collection("clarity_agent_smart_chunks")
        collection.delete(ids=[chunk_id])
        return True, None
    except Exception as e:
        return False, str(e)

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

def run_clarity_flow_thread(user_text: str, ingestion_id: str):
    audit_logger = AuditLogger()
    try:
        with open(PROCESS_STATUS_FILE, 'w') as f:
            json.dump({"current_ingestion_id": ingestion_id}, f)
        flow_instance = ChunkingFlow()
        st.session_state.last_run_state = flow_instance.kickoff(inputs={'text_to_ingest': user_text})
    except Exception:
        tb_str = traceback.format_exc()
        if not audit_logger.current_session_data:
             audit_logger.start_session(ingestion_id)
        audit_logger.log(('ERROR', f"A critical error occurred:\n{tb_str}", "Flow Execution Failed"))
    finally:
        if audit_logger.current_session_data:
            audit_logger.end_session(st.session_state.get('last_run_state'))
        with open(PROCESS_STATUS_FILE, 'w') as f:
            json.dump({}, f)

def run_ui():
    st.title("ClarityAgent RAG System")
    
    if 'initialized' not in st.session_state:
        st.session_state.flow_running = False
        st.session_state.ingestion_id = None
        if os.path.exists(PROCESS_STATUS_FILE):
            try:
                with open(PROCESS_STATUS_FILE, 'r') as f:
                    status = json.load(f)
                    ingestion_id = status.get("current_ingestion_id")
                    if ingestion_id:
                        log_file_path = os.path.join(LOG_DIR, f"{ingestion_id}.json")
                        is_finished = False
                        if os.path.exists(log_file_path):
                            with open(log_file_path, 'r') as log_f:
                                log_data = json.load(log_f)
                                if log_data.get("end_time"): is_finished = True
                        if not is_finished:
                            st.session_state.flow_running = True
                            st.session_state.ingestion_id = ingestion_id
                        else:
                            with open(PROCESS_STATUS_FILE, 'w') as f_clean: json.dump({}, f_clean)
            except (json.JSONDecodeError, FileNotFoundError):
                with open(PROCESS_STATUS_FILE, 'w') as f_clean: json.dump({}, f_clean)
        st.session_state.initialized = True

    if 'selected_ingestion_id' not in st.session_state: st.session_state.selected_ingestion_id = None
    
    crew_structure = discover_crews_and_agents()
    
    tab_names = ["Process Document", "Clarity Retrieval", "Knowledge Graph", "View Smart Chunks", "View Tags", "View Rules", "Audit Logs", "Configuration"]
    
    selected_tab = option_menu(
        menu_title=None, options=tab_names,
        icons=['play-circle', 'chat-dots', 'diagram-3', 'card-text', 'tags', 'rulers', 'archive', 'gear'],
        menu_icon="cast", default_index=0, orientation="horizontal",
    )
    
    if selected_tab == "Process Document":
        st.header("1. Input Document")
        if st.session_state.flow_running:
            st.warning("A process is currently running. You can monitor it below.")
            if st.button("Force Reset Application State", type="secondary"):
                if os.path.exists(PROCESS_STATUS_FILE):
                    with open(PROCESS_STATUS_FILE, 'w') as f:
                        json.dump({}, f)
                st.session_state.flow_running = False
                st.session_state.ingestion_id = None
                st.toast("Application state has been reset.", icon="✅")
                time.sleep(1)
                st.rerun()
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
                # --- START: ROBUST RENDERING LOGIC ---
                # This logic is for INGESTION logs, which have a nested structure.
                # First, check if the parsed_log has the structure of an ingestion log.
                global_log_container = parsed_log.get("__global__", {})
                if isinstance(global_log_container, dict):
                    global_log_entries = global_log_container.get("__global__", [])
                    if global_log_entries:
                        with st.expander("Overall Process Logs", expanded=True):
                            for log_tuple in global_log_entries:
                                render_log_entry_ui(log_tuple, is_output=True)

                    for chunk_name, chunk_data in parsed_log.items():
                        if chunk_name == "__global__":
                            continue
                        
                        with st.expander(f"Workstream for: **{chunk_name}**", expanded=True):
                            crew_render_order = ['tags_crew', 'rule_crew'] 
                            for crew_name in crew_render_order:
                                if crew_name in chunk_data:
                                    agents = chunk_data[crew_name]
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
                # --- END: ROBUST RENDERING LOGIC ---

                if st.session_state.flow_running and (not log_data or not log_data.get("end_time")):
                    st.info("Processing in progress...")

    elif selected_tab == "Clarity Retrieval":
        render_retrieval_tab()
    
    elif selected_tab == "Knowledge Graph":
        render_knowledge_graph_tab()

    elif selected_tab == "View Smart Chunks":
        st.header("Final 'Smart Chunks' Database")
        st.info("This view shows each unique chunk stored in the vector database, along with its associated metadata.")
        c1, c2 = st.columns(2)
        if c1.button("Load/Refresh Smart Chunks", key="refresh_smart_chunks"):
            try:
                db = chromadb.PersistentClient(path="./chroma_db_main_rag")
                collection = db.get_collection("clarity_agent_smart_chunks")
                data = collection.get(include=["documents", "metadatas"])
                if not data['ids']:
                    st.session_state.smart_chunks_data = pd.DataFrame()
                else:
                    records = []
                    for i, doc_id in enumerate(data['ids']):
                        meta = data['metadatas'][i]
                        try:
                            tag_ids_list = json.loads(meta.get('tag_ids', '[]'))
                        except (json.JSONDecodeError, TypeError): tag_ids_list = ["Parse Error"]
                        try:
                            rule_ids_list = json.loads(meta.get('rule_ids', '[]'))
                        except (json.JSONDecodeError, TypeError): rule_ids_list = ["Parse Error"]
                        records.append({
                            "Chunk Hash": doc_id, "Text": data['documents'][i],
                            "Tag IDs": tag_ids_list, "Rule IDs": rule_ids_list
                        })
                    st.session_state.smart_chunks_data = pd.DataFrame(records)
            except ValueError:
                st.toast("Smart Chunks database is empty or does not exist.", icon="ℹ️")
                st.session_state.smart_chunks_data = pd.DataFrame()
            except Exception as e:
                st.error(f"Failed to load database: {e}")
                st.session_state.smart_chunks_data = pd.DataFrame()
        if c2.button("Clear Smart Chunks Database", key="clear_chunks", type="primary"):
            try:
                db = chromadb.PersistentClient(path="./chroma_db_main_rag")
                db.delete_collection(name="clarity_agent_smart_chunks")
                st.toast("Smart Chunks database cleared!", icon="✅")
                if 'smart_chunks_data' in st.session_state: del st.session_state.smart_chunks_data
                st.rerun()
            except ValueError: st.toast("Smart Chunks database was already empty.", icon="ℹ️")
            except Exception as e: st.error(f"Failed to clear database: {e}")
        
        st.divider()
        if 'smart_chunks_data' in st.session_state and not st.session_state.smart_chunks_data.empty:
            df = st.session_state.smart_chunks_data
            st.info(f"Displaying {len(df)} unique smart chunks.")
            header_cols = st.columns([3, 6, 1])
            header_cols[0].markdown("**Chunk Hash**")
            header_cols[1].markdown("**Content & Metadata**")
            header_cols[2].markdown("**Action**")
            for index, row in df.iterrows():
                col1, col2, col3 = st.columns([3, 6, 1])
                with col1:
                    st.code(row["Chunk Hash"])
                with col2:
                    with st.expander("View Chunk Details", expanded=False):
                        st.markdown("**Content:**"); st.text(row["Text"])
                        st.markdown("**Tag IDs:**"); st.json(row["Tag IDs"])
                        st.markdown("**Rule IDs:**"); st.json(row["Rule IDs"])
                with col3:
                    if st.button("🗑️", key=f"delete_{row['Chunk Hash']}", help="Delete this chunk permanently"):
                        success, error_msg = delete_chunk_from_db(row['Chunk Hash'])
                        if success:
                            st.toast(f"Chunk deleted successfully!", icon="✅")
                            if 'smart_chunks_data' in st.session_state: del st.session_state.smart_chunks_data
                            time.sleep(1)
                            st.rerun()
                        else:
                            st.error(f"Failed to delete chunk: {error_msg}")
        else:
            st.warning("No data to display. Ingest a document and then click 'Load/Refresh' to view database content.")

    elif selected_tab == "View Tags":
        st.header("Master Tag Database")
        c1, c2 = st.columns(2)
        if c1.button("Load/Refresh Tags", key="refresh_tags"):
            try:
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
            try:
                db = chromadb.PersistentClient(path="./chroma_db_main_rag")
                db.delete_collection(name="master_tags")
                st.toast("Tags database cleared!", icon="✅"); st.session_state.tags_data = pd.DataFrame()
            except ValueError: st.toast("Tags database was already empty.", icon="ℹ️")
            except Exception as e: st.error(f"Failed to clear database: {e}")
        if 'tags_data' in st.session_state and not st.session_state.tags_data.empty:
            st.info(f"Displaying {len(st.session_state.tags_data)} unique tags.")
            st.dataframe(st.session_state.tags_data, use_container_width=True, hide_index=True)
        else: st.warning("No data to display. Click 'Load/Refresh' to view database content.")

    elif selected_tab == "View Rules":
        st.header("Master Rule Database")
        c1, c2 = st.columns(2)
        if c1.button("Load/Refresh Rules", key="refresh_rules"):
            try:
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
            try:
                db = chromadb.PersistentClient(path="./chroma_db_main_rag")
                db.delete_collection(name="master_rules")
                st.toast("Rules database cleared!", icon="✅"); st.session_state.rules_data = pd.DataFrame()
            except ValueError: st.toast("Rules database was already empty.", icon="ℹ️")
            except Exception as e: st.error(f"Failed to clear database: {e}")
        if 'rules_data' in st.session_state and not st.session_state.rules_data.empty:
            st.info(f"Displaying {len(st.session_state.rules_data)} unique rules.")
            st.dataframe(st.session_state.rules_data, use_container_width=True, hide_index=True)
        else: st.warning("No data to display. Click 'Load/Refresh' to view database content.")

    elif selected_tab == "Audit Logs":
        st.header("Ingestion Audit Trail")
        if st.session_state.selected_ingestion_id:
            if st.button("⬅️ Back to Summary"):
                st.session_state.selected_ingestion_id = None
                st.rerun()
            
            log_data = load_detailed_log(st.session_state.selected_ingestion_id)
            if log_data:
                st.subheader(f"Summary for ID:")
                st.code(log_data['ingestion_id'])
                
                st.divider()
                st.subheader("Detailed Agent Workstream")
                
                _, parsed_log = load_and_parse_live_log(st.session_state.selected_ingestion_id, crew_structure)

                is_retrieval_log = "log_entries" in log_data

                if is_retrieval_log:
                    crew_render_order = ['retrieval_crew'] 
                    for crew_name in crew_render_order:
                         if crew_name in parsed_log:
                            agents = parsed_log[crew_name]
                            if any(data["logs"] or data["output"] for data in agents.values()):
                                for agent_role, data in agents.items():
                                    if data["logs"] or data["output"]:
                                        deliberation_col, output_col = st.columns(2)
                                        with deliberation_col:
                                            with st.container(border=True):
                                                st.markdown(f"**Agent Deliberation:** `{agent_role}`")
                                                for log_tuple in data["logs"]: render_log_entry_ui(log_tuple, is_output=False)
                                        with output_col:
                                            with st.container(border=True):
                                                st.markdown(f"**Agent Final Output:** `{agent_role}`")
                                                if data["output"]: render_log_entry_ui(data["output"], is_output=True)
                                                else: st.info("Waiting for final output...")
                                st.divider()
                else:
                    global_log_container = parsed_log.get("__global__", {})
                    if "__global__" in global_log_container:
                        global_log_entries = global_log_container.get("__global__", [])
                        if global_log_entries:
                            with st.expander("Overall Process Logs", expanded=True):
                                for log_tuple in global_log_entries: render_log_entry_ui(log_tuple, is_output=True)

                    for chunk_name, chunk_data in parsed_log.items():
                        if chunk_name == "__global__": continue
                        with st.expander(f"Workstream for: **{chunk_name}**", expanded=True):
                            crew_render_order = ['tags_crew', 'rule_crew'] 
                            for crew_name in crew_render_order:
                                if crew_name in chunk_data:
                                    agents = chunk_data[crew_name]
                                    if any(data["logs"] or data["output"] for data in agents.values()):
                                        st.subheader(f"Crew: {crew_name.replace('_', ' ').title()}")
                                        for agent_role, data in agents.items():
                                            if data["logs"] or data["output"]:
                                                deliberation_col, output_col = st.columns(2)
                                                with deliberation_col:
                                                    with st.container(border=True):
                                                        st.markdown(f"**Agent Deliberation:** `{agent_role}`")
                                                        for log_tuple in data["logs"]: render_log_entry_ui(log_tuple, is_output=False)
                                                with output_col:
                                                    with st.container(border=True):
                                                        st.markdown(f"**Agent Final Output:** `{agent_role}`")
                                                        if data["output"]: render_log_entry_ui(data["output"], is_output=True)
                                                        else: st.info("No final output recorded.")
                                        st.divider()
            else:
                st.warning("Could not load log data for this session.")
        else:
            st.info("This table shows a history of all processed documents.")
            
            # --- START: ADDED CLEAR BUTTON ---
            col1, col2 = st.columns([1, 6])
            with col1:
                if st.button("Refresh Index"): 
                    st.cache_data.clear()
                    st.rerun()
            with col2:
                if st.button("Clear All Audit Logs", type="primary"):
                    if os.path.exists(INDEX_FILE):
                        os.remove(INDEX_FILE)
                    for filename in os.listdir(LOG_DIR):
                        if filename.endswith(".json"):
                            os.remove(os.path.join(LOG_DIR, filename))
                    st.cache_data.clear()
                    st.success("All audit logs and the index have been cleared.")
                    time.sleep(1)
                    st.rerun()
            # --- END: ADDED CLEAR BUTTON ---
            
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

    elif selected_tab == "Configuration":
        st.header("System Configuration")
        with st.form(key="general_config_form"):
            st.subheader("Text Chunking & Summarization Settings")
            current_config = load_config()
            splitter_options = {"Sentence Splitter": "sentence", "Simple Token Splitter": "simple"}
            current_splitter_display = [k for k, v in splitter_options.items() if v == current_config.get("splitter_type")][0]
            splitter_selection = st.selectbox("Chunking Method", options=splitter_options.keys(), index=list(splitter_options.keys()).index(current_splitter_display))
            chunk_size = st.number_input("Chunk Size (tokens)", value=current_config.get("chunk_size", 1024), min_value=128, max_value=8192, step=128)
            enable_overlap = st.checkbox("Enable Chunk Overlap", value=current_config.get("enable_overlap", True))
            chunk_overlap = st.number_input("Chunk Overlap (tokens)", value=current_config.get("chunk_overlap", 50), min_value=10, max_value=1024, step=10)
            available_models = get_ollama_models()
            current_summary_model = current_config.get("summarization_llm", "llama3")
            if available_models:
                try: index = available_models.index(current_summary_model)
                except ValueError: index = 0
                summarization_llm = st.selectbox("Summarization LLM", options=available_models, index=index, key="llm_summarization")
            else:
                summarization_llm = st.text_input("Summarization LLM", value=current_summary_model, key="llm_summarization")
            if st.form_submit_button("Save General Settings"):
                current_config['splitter_type'] = splitter_options[splitter_selection]
                current_config['chunk_size'] = chunk_size
                current_config['enable_overlap'] = enable_overlap
                current_config['chunk_overlap'] = chunk_overlap
                current_config['summarization_llm'] = summarization_llm
                save_config(current_config)
                st.success("General settings saved!")
        st.divider()
        with st.form(key="agent_config_form"):
            st.subheader("Agent LLM Assignments")
            agents_yaml_path = 'src/clarityagent/crews/tags_crew/config/agents.yaml'
            try:
                with open(agents_yaml_path, 'r') as f: agents_config_data = yaml.safe_load(f)
                if not available_models: st.warning("Could not fetch models from Ollama. Falling back to text input.")
                agent_llm_assignments = {}
                for agent_name, agent_details in agents_config_data.items():
                    label = agent_name.replace('_', ' ').title()
                    current_model = agent_details.get('llm', 'ollama/llama3').split('/')[-1]
                    if available_models:
                        try: index = available_models.index(current_model)
                        except ValueError: index = 0
                        selected_model = st.selectbox(label, options=available_models, index=index, key=f"llm_{agent_name}")
                        agent_llm_assignments[agent_name] = f"ollama/{selected_model}"
                    else:
                        selected_model = st.text_input(label, value=current_model, key=f"llm_{agent_name}")
                        agent_llm_assignments[agent_name] = f"ollama/{selected_model}"
                if st.form_submit_button("Save Agent LLMs"):
                    for agent_name, new_llm in agent_llm_assignments.items():
                        agents_config_data[agent_name]['llm'] = new_llm
                    with open(agents_yaml_path, 'w') as f:
                        yaml.dump(agents_config_data, f, default_flow_style=False, sort_keys=False)
                    st.success("Agent LLM assignments saved!")
            except FileNotFoundError:
                st.error(f"Could not find agent config file: {agents_yaml_path}")
    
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
            time.sleep(1)
            st.rerun()
        else:
            time.sleep(1.5)
            st.rerun()

if __name__ == "__main__":
    run_ui()