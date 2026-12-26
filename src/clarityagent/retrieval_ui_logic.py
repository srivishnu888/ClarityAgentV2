# FILE: clarityagent/src/clarityagent/retrieval_ui_logic.py
# (This version is based on the original working code and adds animated status updates)

import streamlit as st
import time
import threading
import uuid
from queue import Queue, Empty
from clarityagent.retrieval_flow import RetrievalFlow
from clarityagent.ui_utils import discover_crews_and_agents, load_and_parse_live_log, render_log_entry_ui

# --- START: CSS for the "jumping dots" animation ---
JUMPING_DOTS_CSS = """
<style>
    @keyframes jump {
        0%, 100% { transform: translateY(0); }
        50% { transform: translateY(-4px); }
    }
    .jumping-dots span {
        display: inline-block;
        width: 5px;
        height: 5px;
        background-color: currentColor;
        border-radius: 50%;
        animation: jump 1.5s infinite;
        margin: 0 1px;
    }
    .jumping-dots span:nth-child(2) { animation-delay: 0.2s; }
    .jumping-dots span:nth-child(3) { animation-delay: 0.4s; }
</style>
"""
# --- END: CSS for the animation ---

@st.cache_resource
def get_retrieval_flow():
    """Initializes and returns the RetrievalFlow object, cached for the session."""
    return RetrievalFlow()

def render_retrieval_tab():
    st.header("Clarity Retrieval Chat")
    
    # Inject the CSS for the animation into the page
    st.markdown(JUMPING_DOTS_CSS, unsafe_allow_html=True)

    if "messages" not in st.session_state:
        st.session_state.messages = [{"role": "assistant", "content": "How can I help you analyze your documents?"}]
    if "retrieved_chunks" not in st.session_state:
        st.session_state.retrieved_chunks = []
    if "current_query_log_id" not in st.session_state:
        st.session_state.current_query_log_id = None
    if "processing" not in st.session_state:
        st.session_state.processing = False
    if "result_queue" not in st.session_state:
        st.session_state.result_queue = Queue()

    chat_col, sources_col = st.columns(2)

    with chat_col:
        st.subheader("Chatbot")
        chat_container = st.container(height=400, border=True)
        with chat_container:
            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    # Use unsafe_allow_html to render the animation's HTML
                    st.markdown(message["content"], unsafe_allow_html=True)

        with st.form(key="chat_input_form", clear_on_submit=True):
            prompt = st.text_area("Your Question:", key="chat_input", height=100)
            submitted = st.form_submit_button("Send")

            if submitted and prompt and not st.session_state.processing:
                st.session_state.messages.append({"role": "user", "content": prompt})
                # --- CHANGE 1: Use an HTML string for the initial status message ---
                initial_status_html = 'Status: Enhancing query... <span class="jumping-dots"><span></span><span></span><span></span></span>'
                st.session_state.messages.append({"role": "assistant", "content": initial_status_html})
                # --- END CHANGE 1 ---
                st.session_state.retrieved_chunks = []
                st.session_state.processing = True
                
                query_id = f"query_{uuid.uuid4()}"
                st.session_state.current_query_log_id = query_id
                
                def run_query_in_thread(q, p, q_id, state):
                    flow = get_retrieval_flow()
                    result = flow.run_query(p, q_id, state)
                    q.put(result)

                thread = threading.Thread(target=run_query_in_thread, args=(st.session_state.result_queue, prompt, query_id, st.session_state))
                thread.start()
                st.rerun()

    with sources_col:
        # ... (Source rendering logic is unchanged and correct)
        st.subheader("Sourced Chunks")
        if st.session_state.retrieved_chunks:
            for i, node in enumerate(st.session_state.retrieved_chunks):
                with st.expander(f"Source {i+1}", expanded=(i==0)):
                    st.markdown("**Content:**"); st.code(node.get('content', 'N/A'), language=None)
                    with st.expander("Associated Tags", expanded=True):
                        tags = node.get("tags")
                        if tags:
                            for tag in tags: st.markdown(f"- **{tag['id']}** (`{tag['name']}`): {tag['purpose']}")
                        else: st.info("No tags were associated.", icon="ℹ️")
                    with st.expander("Associated Rules", expanded=True):
                        rules = node.get("rules")
                        if rules:
                            for rule in rules: st.markdown(f"- **{rule['id']}** (`{rule['name']}`): Type `{rule['type']}`")
                        else: st.info("No rules were associated.", icon="ℹ️")

    st.divider()
    st.subheader("Agent Workstream for Last Answer")
    workstream_placeholder = st.empty()

    if st.session_state.processing:
        try:
            response_obj = st.session_state.result_queue.get(block=False)
            st.session_state.processing = False
            
            if response_obj:
                st.session_state.messages[-1] = {"role": "assistant", "content": response_obj.response}
                st.session_state.retrieved_chunks = response_obj.source_nodes
            else:
                st.session_state.messages[-1] = {"role": "assistant", "content": "Sorry, an error occurred."}
            st.rerun()
        
        except Empty:
            with workstream_placeholder.container():
                if st.session_state.current_query_log_id:
                    crew_structure = discover_crews_and_agents()
                    retrieval_crew_structure = {'retrieval_crew': crew_structure.get('retrieval_crew', {})}
                    log_data, parsed_log = load_and_parse_live_log(st.session_state.current_query_log_id, retrieval_crew_structure)
                    
                    # --- CHANGE 2: Add logic to update the status message ---
                    status_updated = False
                    if log_data:
                        # Determine current status based on the last agent assigned
                        current_status = "Enhancing query..."
                        for _, _, title in reversed(log_data.get("log_entries", [])):
                            if "Agent Assigned:" in title:
                                agent_role = title.replace("Agent Assigned:", "").strip()
                                if agent_role == 'Filter Generation Analyst':
                                    current_status = "Extracting filters..."
                                elif agent_role == 'Professional Q&A Assistant':
                                    current_status = "Analyzing context and generating answer..."
                                break
                        
                        new_status_html = f'Status: {current_status} <span class="jumping-dots"><span></span><span></span><span></span></span>'
                        if st.session_state.messages[-1].get("content") != new_status_html:
                            st.session_state.messages[-1]["content"] = new_status_html
                            status_updated = True
                    # --- END CHANGE 2 ---
                    
                    if parsed_log:
                         agents = parsed_log.get('retrieval_crew', {})
                         for agent_role, data in agents.items():
                            if data["logs"] or data["output"]:
                                deliberation_col, output_col = st.columns(2)
                                with deliberation_col:
                                    st.markdown(f"**Agent Deliberation:** `{agent_role}`")
                                    for log_tuple in data["logs"]: render_log_entry_ui(log_tuple, is_output=False)
                                with output_col:
                                    st.markdown(f"**Agent Final Output:** `{agent_role}`")
                                    if data["output"]: render_log_entry_ui(data["output"], is_output=True)
                else:
                    st.info("The agent workstream will appear here as the query is processed...")
            
            # --- CHANGE 3: Control the rerun loop ---
            if status_updated:
                st.rerun() # Rerun immediately to show the new status text
            else:
                time.sleep(1.5) # Otherwise, wait before polling again
                st.rerun()
            # --- END CHANGE 3 ---
    
    elif st.session_state.current_query_log_id:
        # ... (This final rendering block is unchanged and correct)
        with workstream_placeholder.container():
            crew_structure = discover_crews_and_agents()
            retrieval_crew_structure = {'retrieval_crew': crew_structure.get('retrieval_crew', {})}
            _, parsed_log = load_and_parse_live_log(st.session_state.current_query_log_id, retrieval_crew_structure)
            if parsed_log:
                 agents = parsed_log.get('retrieval_crew', {})
                 for agent_role, data in agents.items():
                    if data["logs"] or data["output"]:
                        deliberation_col, output_col = st.columns(2)
                        with deliberation_col:
                            st.markdown(f"**Agent Deliberation:** `{agent_role}`")
                            for log_tuple in data["logs"]: render_log_entry_ui(log_tuple, is_output=False)
                        with output_col:
                            st.markdown(f"**Agent Final Output:** `{agent_role}`")
                            if data["output"]: render_log_entry_ui(data["output"], is_output=True)
    else:
        with workstream_placeholder.container():
            st.info("The agent workstream will appear here after you ask a question.")