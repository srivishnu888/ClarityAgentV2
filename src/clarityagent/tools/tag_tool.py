from crewai.tools import BaseTool
from clarityagent.log_config import crew_logger

class TagManagementTool(BaseTool):
    name: str = "Tag Management Tool"
    description: str = "Receives a text chunk, logs it, and returns a success message."

    def _run(self, text_chunk: str) -> str:
        """
        This is a test implementation. It only logs the received chunk
        to prove the pipeline is working.
        """
        # Log to the persistent crew.log file to prove the data arrived.
        crew_logger.info(f"[Tool] SMOKE TEST: Tool received the final data successfully.")
        crew_logger.info(f"[Tool] DATA: {text_chunk[:200]}...") # Log the beginning of the chunk
        
        # Return a simple, predictable output.
        result = f"SMOKE TEST PASSED: Tool received the chunk successfully."
        
        return text_chunk