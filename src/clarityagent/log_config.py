# FILE: clarityagent/src/clarityagent/log_config.py
# (This is the complete, corrected version)

import logging
import os

LOG_DIR = "logs"
if not os.path.exists(LOG_DIR):
    os.makedirs(LOG_DIR)

def setup_logger(name, log_file, level=logging.INFO):
    """Function to setup as many loggers as you want"""
    
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # This prevents logs from propagating to the root logger, which can cause duplicates in the console
    logger.propagate = False

    # --- THIS IS THE FIX: Added encoding='utf-8' ---
    handler = logging.FileHandler(os.path.join(LOG_DIR, log_file), mode='a', encoding='utf-8')
    handler.setLevel(level)

    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    
    # Prevents adding duplicate handlers on re-runs in some environments
    if not logger.handlers:
        logger.addHandler(handler)
        
    return logger

# These will now create logs that can handle any character
flow_logger = setup_logger('FlowLogger', 'flow.log')
crew_logger = setup_logger('CrewLogger', 'crew.log')