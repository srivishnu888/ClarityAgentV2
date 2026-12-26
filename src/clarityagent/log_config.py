import logging
import os

LOG_DIR = "logs"
if not os.path.exists(LOG_DIR):
    os.makedirs(LOG_DIR)

def setup_logger(name, log_file, level=logging.INFO):
    """Function to setup as many loggers as you want"""
    
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    logger.propagate = False

    handler = logging.FileHandler(os.path.join(LOG_DIR, log_file), mode='a')
    handler.setLevel(level)

    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    
    if not logger.handlers:
        logger.addHandler(handler)
        
    return logger

flow_logger = setup_logger('FlowLogger', 'flow.log')
crew_logger = setup_logger('CrewLogger', 'crew.log')