# FILE: clarityagent/src/clarityagent/crews/retrieval_crew/retrieval_crew.py
# (This is the final, correct version that passes the logger to the tool)

import yaml
from crewai import Agent, Crew, Task, LLM, Process
import os
from crewai.knowledge.source.pdf_knowledge_source import PDFKnowledgeSource

from clarityagent.tools.combined_retrieval_tool import CombinedRetrievalTool
from clarityagent.tools.hybrid_search_tool import HybridSearchTool
from clarityagent.models.models import FinalAnswer
from clarityagent.utils.listeners import ClarityUIListener
from clarityagent.logger import AuditLogger

class RetrievalCrew:
    def __init__(self, audit_logger: AuditLogger):
        self.audit_logger = audit_logger
        self.agents_config = self._load_yaml('config/agents.yaml')
        self.tasks_config = self._load_yaml('config/tasks.yaml')

    def _load_yaml(self, path: str) -> dict:
        current_dir = os.path.dirname(__file__)
        full_path = os.path.join(current_dir, path)
        with open(full_path, 'r') as f:
            return yaml.safe_load(f)

    def setup_crew(self) -> Crew:
        # --- LLM, KB, and Tool setup ---
        fast_llm = LLM(model="gemini/gemini-1.5-flash")
        powerful_llm = LLM(model="gemini/gemini-1.5-pro")
        roles_kb = PDFKnowledgeSource(file_paths=["KB Article 1.pdf"])
        tagging_kb = PDFKnowledgeSource(file_paths=["tagKB.pdf"])
        rules_kb = PDFKnowledgeSource(file_paths=["KB_Article_BFS_Rules.pdf"])
        embedder_config = {"provider": "ollama", "config": {"model": "nomic-embed-text"}}
        combined_retrieval_tool = CombinedRetrievalTool()
        
        # --- START: THIS IS THE CRITICAL CHANGE ---
        # We instantiate the HybridSearchTool and pass the crew's audit_logger
        # instance directly to it. This is called Dependency Injection.
        hybrid_search_tool = HybridSearchTool(audit_logger=self.audit_logger)
        # --- END: THIS IS THE CRITICAL CHANGE ---

        # --- Agent Definitions ---
        query_enhancing_agent = Agent(
            config=self.agents_config['query_enhancing_agent'], 
            llm=fast_llm,
            knowledge_sources=[roles_kb],
            embedder=embedder_config
        )
        
        filter_generation_agent = Agent(
            config=self.agents_config['filter_generation_agent'], 
            tools=[combined_retrieval_tool],
            llm=powerful_llm,
            knowledge_sources=[tagging_kb, rules_kb],
            embedder=embedder_config
        )
        
        answer_synthesis_agent = Agent(
            config=self.agents_config['answer_synthesis_agent'], 
            # The agent receives the tool that already has the logger configured.
            tools=[hybrid_search_tool],
            llm=powerful_llm
        )

        # --- Task Definitions (No callbacks are needed) ---
        query_enhancement_task = Task(
            config=self.tasks_config['query_enhancement_task'], 
            agent=query_enhancing_agent
        )
        
        filter_generation_task = Task(
            config=self.tasks_config['filter_generation_task'], 
            agent=filter_generation_agent, 
            context=[query_enhancement_task]
        )
        
        answer_synthesis_task = Task(
            config=self.tasks_config['answer_synthesis_task'],
            agent=answer_synthesis_agent,
            context=[query_enhancement_task, filter_generation_task], 
            output_pydantic=FinalAnswer
        )

        # The listener captures all agent and task events for the UI
        clarity_listener = ClarityUIListener(audit_logger=self.audit_logger)

        return Crew(
            agents=[query_enhancing_agent, filter_generation_agent, answer_synthesis_agent],
            tasks=[query_enhancement_task, filter_generation_task, answer_synthesis_task],
            process=Process.sequential,
            manager_llm=powerful_llm,
            listeners=[clarity_listener],
            verbose=True
        )