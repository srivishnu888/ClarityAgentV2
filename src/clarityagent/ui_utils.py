import streamlit as st
import yaml
import json
import os

LOG_DIR = "logs"
CREWS_DIR = os.path.join("src", "clarityagent", "crews")

@st.cache_data(ttl=600)
def discover_crews_and_agents():
    structure = {}
    if not os.path.exists(CREWS_DIR):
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

def _parse_entries_into_workstream(entries, crew_structure):
    """A helper function to parse a flat list of log entries into the structured workstream format."""
    workstream = {
        crew: {agent: {"logs": [], "output": None} for agent in agents}
        for crew, agents in crew_structure.items()
    }
    workstream["__global__"] = []

    current_agent_role = None
    for log_tuple in entries:
        if len(log_tuple) < 3:
            continue
        log_type, content, title = log_tuple
        
        assigned_to_agent = False
        
        temp_role = None
        for crew, agents in crew_structure.items():
            for role in agents:
                if role in title:
                    temp_role = role
                    break
        if temp_role:
            current_agent_role = temp_role
        
        if current_agent_role:
            crew_for_role = next((c for c, a in crew_structure.items() if current_agent_role in a), None)
            if crew_for_role:
                if "Final Answer:" in title:
                    workstream[crew_for_role][current_agent_role]["output"] = (log_type, content, title)
                    assigned_to_agent = True
                else:
                    workstream[crew_for_role][current_agent_role]["logs"].append((log_type, content, title))
                    assigned_to_agent = True

        if not assigned_to_agent:
            workstream["__global__"].append((log_type, content, title))
            
    return workstream

def load_and_parse_live_log(ingestion_id, crew_structure):
    """
    Loads a log file and correctly parses it for either the chunked ingestion flow
    or the flat retrieval (query) flow, handling both in-progress and completed states.
    """
    log_file = os.path.join(LOG_DIR, f"{ingestion_id}.json")
    if not os.path.exists(log_file):
        return None, {}
    try:
        with open(log_file, 'r') as f:
            log_data = json.load(f)
    except (json.JSONDecodeError, FileNotFoundError):
        return None, {}

    # --- START: ROBUST PARSING LOGIC ---
    # Case 1: This is a retrieval log (completed or in-progress).
    # The definitive check is the presence of the "log_entries" key in the final log.
    # For live logs, we check if it's NOT a chunked ingestion log.
    if "log_entries" in log_data:
        parsed_log = _parse_entries_into_workstream(log_data["log_entries"], crew_structure)
        return log_data, parsed_log

    # Case 2: This is an ingestion log (in-progress or complete).
    elif "chunk_logs" in log_data and isinstance(log_data["chunk_logs"], dict):
        log_contexts = log_data["chunk_logs"]
        
        # This handles a special case for the live retrieval view. While the query is running,
        # the log file temporarily has a chunk_logs structure with only a global key.
        if list(log_contexts.keys()) == ['__global__']:
            global_entries = log_contexts.get('__global__', [])
            parsed_log = _parse_entries_into_workstream(global_entries, crew_structure)
            return log_data, parsed_log
        
        # This is the standard path for a multi-chunk document ingestion.
        else:
            parsed_log = {}
            for context_name, entries in log_contexts.items():
                parsed_log[context_name] = _parse_entries_into_workstream(entries, crew_structure)
            return log_data, parsed_log
    
    # Fallback for any other unexpected format.
    else:
        return log_data, {}
    # --- END: ROBUST PARSING LOGIC ---

def render_log_entry_ui(log_tuple, is_output=False):
    log_type, content, title = log_tuple
    icon_map = {"PLAN": "📝", "OUTPUT": "✅", "NOTE": "ℹ️", "ERROR": "❌"}
    icon = icon_map.get(log_type, "ℹ️")

    # Custom rendering for Similarity Comparison
    if title == "Similarity Comparison" and isinstance(content, dict):
        with st.expander(f"**{icon} {title}**", expanded=True):
            score = float(content.get("similarity_score", 0.0))
            st.metric("Cosine Similarity Score", f"{score:.4f}")
            st.markdown("**Candidate Tag to be Added:**")
            candidate_tag = content.get('candidate_tag', {})
            st.code(f"Name: {candidate_tag.get('name')}\nPurpose: {candidate_tag.get('purpose')}", language='text')
            st.markdown("**Closest Existing Tag in Database:**")
            existing_tag = content.get('existing_tag', {})
            st.code(f"Name: {existing_tag.get('name')}\nPurpose: {existing_tag.get('purpose')}", language='text')
        return

    # Custom rendering for Tag Updated
    if title == "✅ Decision: Tag Updated" and isinstance(content, dict):
         with st.container(border=True):
            st.markdown(f"**{icon} {title}**")
            st.markdown(f"**Updated Tag ID:** `{content.get('updated_tag_id')}`")
            st.markdown("**New Merged Details:**")
            st.code(f"Name: {content.get('updated_name')}\nPurpose: {content.get('updated_purpose')}", language='text')
         return

    parsed_content = content
    is_complex = isinstance(content, (dict, list))
    if not is_complex and isinstance(content, str):
        try:
            if content.strip().startswith('{') or content.strip().startswith('['):
                maybe_parsed = json.loads(content)
                parsed_content = maybe_parsed
                is_complex = True
        except (json.JSONDecodeError, TypeError):
            pass

    container = st.container(border=True) if is_output else st.expander(f"**{icon} {title}**", expanded=False)
    with container:
        if not is_output:
            st.markdown(f"**{icon} {title}**")
        if is_complex:
            st.json(parsed_content)
        else:
            st.code(str(parsed_content), language="text")