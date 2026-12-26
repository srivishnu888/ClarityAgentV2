import yaml
from crewai import Agent, Crew, Task, LLM
from crewai.knowledge.source.pdf_knowledge_source import PDFKnowledgeSource
import os
from typing import Any

from clarityagent.log_config import crew_logger
from clarityagent.logger import AuditLogger
from clarityagent.models.models import SourcedRuleList
from clarityagent.utils.listeners import ClarityUIListener
from clarityagent.tools.audit_tool import AuditTool
from clarityagent.tools.rule_management_tool import RuleManagementTool
from dotenv import load_dotenv

load_dotenv()

class RuleCrew:
    def __init__(self, audit_logger: AuditLogger, db_client: Any):
        self.audit_logger = audit_logger
        self.db_client = db_client
        self.agents_config = self._load_yaml('config/agents.yaml')
        self.tasks_config = self._load_yaml('config/tasks.yaml')

    def _load_yaml(self, path: str) -> dict:
        current_dir = os.path.dirname(__file__)
        full_path = os.path.join(current_dir, path)
        with open(full_path, 'r') as f:
            return yaml.safe_load(f)

    def setup_crew(self) -> Crew:
        crew_logger.info("Building the Rule Extraction specialist crew.")
        
        clarity_listener = ClarityUIListener(audit_logger=self.audit_logger)
        audit_tool = AuditTool(audit_logger=self.audit_logger)
        rule_management_tool = RuleManagementTool(audit_logger=self.audit_logger, db_client=self.db_client)

        # Use Gemini for intelligent agents
        gemini_llm = LLM(model="gemini/gemini-1.5-pro") 

        # Load the BFS domain knowledge base for the identification agent
        # NOTE: You would replace "KB_Article_BFS_Rules.pdf" with your actual KB file
        bfs_rules_kb = PDFKnowledgeSource(file_paths=["KB_Article_BFS_Rules.pdf"])
        embedder_config = {"provider": "ollama", "config": {"model": "nomic-embed-text"}}

        # Define Agents
        rule_identification_agent = Agent(
            role=self.agents_config['rule_identification_agent']['role'],
            goal=self.agents_config['rule_identification_agent']['goal'],
            backstory=self.agents_config['rule_identification_agent']['backstory'],
            tools=[audit_tool],
            llm=gemini_llm,
            verbose=True,
            knowledge_sources=[bfs_rules_kb],
            embedder=embedder_config,
            reasoning=self.agents_config['rule_identification_agent'].get('reasoning', True),
            max_reasoning_attempts=self.agents_config['rule_identification_agent'].get('max_reasoning_attempts', 3)
        )

        rule_structuring_agent = Agent(
            role=self.agents_config['rule_structuring_agent']['role'],
            goal=self.agents_config['rule_structuring_agent']['goal'],
            backstory=self.agents_config['rule_structuring_agent']['backstory'],
            tools=[rule_management_tool, audit_tool],
            llm=gemini_llm, # Can use the same powerful LLM, though its logic is simpler
            verbose=True,
            reasoning=self.agents_config['rule_structuring_agent'].get('reasoning', False),
            max_reasoning_attempts=self.agents_config['rule_structuring_agent'].get('max_reasoning_attempts', 1)
        )
        
        # Define Tasks
        rule_identification_task = Task(
            config=self.tasks_config['rule_identification_task'], 
            agent=rule_identification_agent, 
            output_pydantic=SourcedRuleList
        )
        
        rule_management_task = Task(
            config=self.tasks_config['rule_management_task'],
            agent=rule_structuring_agent,
            context=[rule_identification_task],
            output_tool=rule_management_tool
        )

        return Crew(
            agents=[rule_identification_agent, rule_structuring_agent],
            tasks=[rule_identification_task, rule_management_task],
            listeners=[clarity_listener],
            verbose=True
        )