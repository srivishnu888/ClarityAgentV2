# FILE: clarityagent/src/clarityagent/ui_utils.py
# (Create this new file)

import streamlit as st
import yaml
import json
import os

# --- Constants for shared use ---
LOG_DIR = "logs"
CREWS_DIR = os.path.join("src", "clarityagent", "crews")

@st.cache_data(ttl=600)
def discover_crews_and_agents():
    """Scans the crews directory to build a data structure of crews and their agents."""
    structure = {}
    if not os.path.exists(CREWS_DIR):
        st.warning(f"Crews directory not found at: {os.path.abspath(CREWS_DIR)}")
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
    """Renders a single log entry, using collapsible expanders for deliberations."""
    log_type, content, title = log_tuple
    icon = "📝" if log_type == "PLAN" else "✅" if log_type == "OUTPUT" else "ℹ️" if log_type == "NOTE" else "❌"
    
    parsed_content = content
    is_complex = isinstance(content, (dict, list))
    
    if not is_complex and isinstance(content, str):
        try:
            if (content.strip().startswith('{') and content.strip().endswith('}')) or \
               (content.strip().startswith('[') and content.strip().endswith(']')):
                maybe_parsed = json.loads(content)
                if isinstance(maybe_parsed, (dict, list)):
                    parsed_content = maybe_parsed
                    is_complex = True
        except (json.JSONDecodeError, TypeError):
            pass

    if is_output:
        with st.container(border=True):
            st.markdown(f"**{icon} {title}**")
            if is_complex:
                st.json(parsed_content)
            else:
                st.code(str(parsed_content), language="text")
    else:
        with st.expander(f"**{icon} {title}**"):
            if is_complex:
                st.json(parsed_content)
            else:
                st.code(str(parsed_content), language="text")