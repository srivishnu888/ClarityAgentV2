# FILE: clarityagent/src/clarityagent/tools/audit_tool.py

import yaml
from typing import Type, Any, Union, Dict
from pydantic import BaseModel, ConfigDict, Field
from crewai.tools import BaseTool
from clarityagent.logger import AuditLogger # Use the central AuditLogger
import json

class AuditToolInput(BaseModel):
    plan: Union[str, Dict[str, Any], None] = Field(None, description="The plan or strategy the agent has formulated. Can be a string or a dictionary.")
    decision: Union[str, Dict[str, Any], None] = Field(None, description="A specific decision made by the agent. Can be a string or a dictionary.")
    reasoning: Union[str, Dict[str, Any], None] = Field(None, description="The reasoning process behind an agent's thought or action. Can be a string or a dictionary.")
    model_config = ConfigDict(extra='allow')

class AuditTool(BaseTool):
    name: str = "Audit Log"
    description: str = "Use this tool to log your reasoning, plans, or decisions to the audit trail to justify your actions and maintain credibility. Provide either 'plan', 'decision', or 'reasoning'. The content can be a string or a dictionary."
    args_schema: Type[BaseModel] = AuditToolInput
    audit_logger: AuditLogger = None

    class Config:
        arbitrary_types_allowed = True

    def __init__(self, audit_logger: AuditLogger, **kwargs):
        super().__init__(**kwargs)
        self.audit_logger = audit_logger

    def _run(self, **kwargs: Any) -> str:
        if not self.audit_logger:
            return "Logger not available."
        
        agent_provided_kwargs = {k: v for k, v in kwargs.items() if k not in ['security_context']}

        if not agent_provided_kwargs:
            return "Audit log: No relevant agent-provided content to log."
        
        # --- YOUR ORIGINAL EXCEPTION HANDLING IS PRESERVED ---
        try:
            log_content = None
            title = "Agent Audit Log"

            # --- YOUR ORIGINAL LOGIC IS PRESERVED ---
            if agent_provided_kwargs.get('plan') is not None:
                log_content = agent_provided_kwargs['plan']
                title = "Agent Plan"
            elif agent_provided_kwargs.get('decision') is not None:
                log_content = agent_provided_kwargs['decision']
                title = "Agent Decision"
            elif agent_provided_kwargs.get('reasoning') is not None:
                log_content = agent_provided_kwargs['reasoning']
                title = "Agent Reasoning"
            else:
                log_content = agent_provided_kwargs 
                title = "Agent Miscellaneous Log"

            if log_content is None:
                return "Audit log: No content extracted for logging."

            # --- YOUR ORIGINAL LOGIC IS PRESERVED ---
            if isinstance(log_content, (str, dict, list)):
                 log_type_for_ui = "PLAN" if title == "Agent Plan" else "NOTE"
                 if title == "Agent Decision":
                     log_type_for_ui = "NOTE"
                 elif title == "Agent Reasoning":
                     log_type_for_ui = "NOTE"

                 # --- THE ONLY CHANGE IS CALLING THE NEW LOGGER ---
                 self.audit_logger.log((log_type_for_ui, log_content, title))
            else:
                 self.audit_logger.log(('NOTE', str(log_content), title))
            
            return "Log entry recorded successfully."
        except Exception as e:
            # --- YOUR ORIGINAL EXCEPTION HANDLING IS PRESERVED ---
            error_payload = { "error": str(e), "raw_input": kwargs }
            self.audit_logger.log(('ERROR', error_payload, "Audit Tool Failure"))
            return f"Error during audit log: {e}"