# FILE: clarityagent/src/clarityagent/crews/tags_crew/tags_crew.py

import yaml
from crewai import Agent, Crew, Task, LLM
from crewai.knowledge.source.pdf_knowledge_source import PDFKnowledgeSource
import os
from typing import Any
import traceback
from clarityagent.log_config import crew_logger
from clarityagent.logger import AuditLogger
from clarityagent.models.models import RoleReport, AnsweredQueryReport, SourcedTagList
from clarityagent.utils.listeners import ClarityUIListener
from clarityagent.tools.audit_tool import AuditTool
from clarityagent.tools.tag_management_tool import TagManagementTool
from dotenv import load_dotenv

load_dotenv()

class TagsCrew:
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
        crew_logger.info("Building the specialist agent assembly line.")
        
        clarity_listener = ClarityUIListener(audit_logger=self.audit_logger)
        audit_tool = AuditTool(audit_logger=self.audit_logger)
        tag_management_tool = TagManagementTool(audit_logger=self.audit_logger, db_client=self.db_client)

        # --- SIMPLIFIED: Use a single, reliable local LLM for all agents ---
        # This removes all complexity related to failover and ensures stability.
        # It uses the CrewAI native LLM wrapper, avoiding all LangChain compatibility issues.
        local_llm = LLM(model="gemini/gemini-1.5-pro") 
        #local_llm = LLM(model="ollama/cogito:8b") 

        # Your original knowledge base logic is preserved
        roles_kb = PDFKnowledgeSource(file_paths=["KB Article 1.pdf"])
        tagging_kb = PDFKnowledgeSource(file_paths=["tagKB.pdf"])
        embedder_config = {"provider": "ollama", "config": {"model": "nomic-embed-text"}}
        
        analytical_tools = [audit_tool]
        manager_tools = [tag_management_tool]

        agents_list = []
        for agent_name, agent_config in self.agents_config.items():
            current_tools = analytical_tools
            if agent_name == 'tag_compiler_agent':
                current_tools = manager_tools

            knowledge_sources = []
            if agent_name in ['role_mapping_agent', 'query_extraction_agent']:
                knowledge_sources = [roles_kb]
            elif agent_name in ['query_tag_extraction_agent', 'category_tag_extraction_agent']:
                knowledge_sources = [tagging_kb]

            agent_instance = Agent(
                role=agent_config['role'],
                goal=agent_config['goal'],
                backstory=agent_config['backstory'],
                tools=current_tools,
                # --- THIS IS THE KEY CHANGE ---
                llm=local_llm, # Assign the single, stable local LLM to all agents
                verbose=True,
                knowledge_sources=knowledge_sources,
                embedder=embedder_config,
                reasoning=agent_config.get('reasoning', True),
                max_reasoning_attempts=agent_config.get('max_reasoning_attempts', 2)
            )
            agents_list.append(agent_instance)
        
        # All your task and agent assignment logic remains exactly the same
        role_mapping_agent = next(a for a in agents_list if a.role == self.agents_config['role_mapping_agent']['role'])
        query_extraction_agent = next(a for a in agents_list if a.role == self.agents_config['query_extraction_agent']['role'])
        query_tag_extraction_agent = next(a for a in agents_list if a.role == self.agents_config['query_tag_extraction_agent']['role'])
        category_tag_extraction_agent = next(a for a in agents_list if a.role == self.agents_config['category_tag_extraction_agent']['role'])
        tag_compiler_agent = next(a for a in agents_list if a.role == self.agents_config['tag_compiler_agent']['role'])

        role_mapping_task = Task(config=self.tasks_config['role_mapping_task'], agent=role_mapping_agent, output_pydantic=RoleReport)
        query_extraction_task = Task(config=self.tasks_config['query_extraction_task'], agent=query_extraction_agent, context=[role_mapping_task], output_pydantic=AnsweredQueryReport)
        query_tag_extraction_task = Task(config=self.tasks_config['query_tag_extraction_task'], agent=query_tag_extraction_agent, context=[query_extraction_task], output_pydantic=SourcedTagList)
        category_tag_extraction_task = Task(config=self.tasks_config['category_tag_extraction_task'], agent=category_tag_extraction_agent, output_pydantic=SourcedTagList)
        
        tag_compilation_task = Task(
            config=self.tasks_config['tag_compilation_task'],
            agent=tag_compiler_agent,
            context=[query_tag_extraction_task, category_tag_extraction_task],
            output_tool=tag_management_tool
        )

        tasks_list = [role_mapping_task, query_extraction_task, query_tag_extraction_task, category_tag_extraction_task, tag_compilation_task]

        #tasks_list = [role_mapping_task]

        return Crew(
            agents=agents_list,
            tasks=tasks_list,
            listeners=[clarity_listener],
            verbose=True
        )