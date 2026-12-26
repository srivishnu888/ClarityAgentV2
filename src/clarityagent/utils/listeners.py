# FILE: clarityagent/src/clarityagent/utils/listeners.py

import json
from pprint import pformat
from pydantic import BaseModel
from crewai.utilities.events import (
    AgentExecutionCompletedEvent,
    TaskStartedEvent,
    LLMCallStartedEvent,
)
from crewai.utilities.events.base_event_listener import BaseEventListener
from clarityagent.logger import AuditLogger
from clarityagent.log_config import crew_logger

class ClarityUIListener(BaseEventListener):
    def __init__(self, audit_logger: AuditLogger):
        super().__init__()
        self.audit_logger = audit_logger
        # --- NEW: State to track the last reasoning plan ---
        self.last_reasoning_plan = {}

    def _log_to_audit(self, log_type: str, content: any, title: str):
        if self.audit_logger:
            self.audit_logger.log((log_type, content, title))

    def _robust_json_parser(self, text: str) -> any:
        # ... (This function is unchanged)
        try:
            if "```json" in text:
                text = text.split("```json")[1].split("```")
            start_pos = min(i for i in [text.find('{'), text.find('[')] if i != -1)
            end_pos = max(text.rfind('}'), text.rfind(']'))
            if start_pos == -1 or end_pos == -1: return text
            json_str = text[start_pos : end_pos + 1]
            return json.loads(json_str)
        except (json.JSONDecodeError, ValueError, IndexError):
            return text

    def setup_listeners(self, crewai_event_bus):
        @crewai_event_bus.on(TaskStartedEvent)
        def on_task_started(source, event: TaskStartedEvent):
            # ... (This handler is unchanged)
            agent_role = source.agent.role if source.agent else "Crew"
            self._log_to_audit('NOTE', f"Task:\n---\n{source.description}", f"Agent Assigned: {agent_role}")
            crew_logger.info(f"TASK STARTED for agent {agent_role}. Details: {pformat(event.__dict__)}")

        @crewai_event_bus.on(LLMCallStartedEvent)
        def on_llm_call_started(source, event: LLMCallStartedEvent):
            # --- FIX: Don't log immediately. Just store the latest reasoning plan. ---
            agent_role = event.agent_role or "System"
            
            full_prompt = "Could not extract reasoning prompt."
            if hasattr(event, 'messages') and isinstance(event.messages, list):
                user_messages = [msg['content'] for msg in event.messages if msg.get('role') == 'user']
                if user_messages:
                    full_prompt = user_messages[-1]
            
            # Store the full prompt for potential logging later
            self.last_reasoning_plan[agent_role] = full_prompt
            crew_logger.info(f"REASONING STARTED for agent {agent_role}.") # Keep file log verbose

        @crewai_event_bus.on(AgentExecutionCompletedEvent)
        def on_agent_execution_completed(source, event: AgentExecutionCompletedEvent):
            agent_name = event.agent.role if event.agent else "Unknown Agent"

            # --- FIX: Log the stored, final reasoning plan BEFORE the final answer ---
            if agent_name in self.last_reasoning_plan:
                full_prompt = self.last_reasoning_plan.pop(agent_name) # Get and remove
                
                # Extract the actual plan for clean UI logging
                actual_plan = "Could not parse reasoning."
                if "Thought:" in full_prompt:
                    actual_plan = "Thought:" + full_prompt.split("Thought:")[-1]
                elif "Reasoning Plan:" in full_prompt:
                    actual_plan = "Reasoning Plan:" + full_prompt.split("Reasoning Plan:")[-1]

                self._log_to_audit('PLAN', actual_plan, f"Final Reasoning: {agent_name}")
                # Also log the full technical prompt for deep debugging
                self._log_to_audit('NOTE', full_prompt, f"[TECHNICAL] Full Prompt: {agent_name}")
            
            # Now, log the final answer as before
            payload = event.output
            if isinstance(payload, str):
                payload = self._robust_json_parser(payload)
            if isinstance(payload, BaseModel):
                payload = payload.model_dump()
            
            self._log_to_audit('OUTPUT', payload, f"Final Answer: {agent_name}")
            crew_logger.info(f"AGENT EXECUTION COMPLETED for agent {agent_name}. Details: {pformat(event.__dict__)}")