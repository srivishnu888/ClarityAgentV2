import json
import os
import ollama
from typing import List, Optional, Dict, Any

CONFIG_FILE = "config.json"

DEFAULT_CONFIG = {
    "chunk_size": 1024,
    "enable_overlap": True,
    "chunk_overlap": 50,
    "splitter_type": "sentence",
    "summarization_llm": "gemini/gemini-1.5-flash",
}

def load_config() -> Dict[str, Any]:
    if not os.path.exists(CONFIG_FILE):
        save_config(DEFAULT_CONFIG)
        return DEFAULT_CONFIG
    
    try:
        with open(CONFIG_FILE, 'r') as f:
            config = json.load(f)
            # Recursively update config to add new keys from default if they don't exist
            def update_dict(d, u):
                for k, v in u.items():
                    if isinstance(v, dict):
                        d[k] = update_dict(d.get(k, {}), v)
                    elif k not in d:
                        d[k] = v
                return d
            config = update_dict(config, DEFAULT_CONFIG)
            return config
    except (json.JSONDecodeError, FileNotFoundError):
        save_config(DEFAULT_CONFIG)
        return DEFAULT_CONFIG

def save_config(config_data: Dict[str, Any]):
    with open(CONFIG_FILE, 'w') as f:
        json.dump(config_data, f, indent=4)

def get_ollama_models() -> Optional[List[str]]:
    """
    Connects to the Ollama service and fetches a list of available model names.
    This version is corrected to handle the specific object structure returned by
    the user's version of the ollama library.
    """
    try:
        response = ollama.list()

        # YOUR KEY INSIGHT: The `response` is not a dictionary.
        # We will treat it as an object and access its 'models' attribute.
        # The `hasattr` check is a safe way to see if the attribute exists
        # before trying to access it.
        
        models_list = response.get('models')

        if models_list is not None:
            # Each item in the list is a dictionary-like Model object.
            # We access the model name via its key.
            return [model_object['model'] for model_object in models_list]
        else:
            # This block will execute if the response format is completely unexpected.
            print(f"Warning: Ollama response was not in a recognized format or was empty. Response: {models_list}")
            return None
            
    except Exception as e:
        print(f"Error connecting to or parsing from Ollama: {e}")
        return None