# FILE: clarityagent/src/clarityagent/models/models.py
# (This file should be updated with the following content)

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import date

# --- Model for Role Mapping ---
class RoleJustification(BaseModel):
    role_name: str = Field(..., description="The name of the identified corporate role, e.g., 'Loan Officer'.")
    justification: str = Field(..., description="The reasoning and specific text snippet from the source that supports why this role is relevant.")

class RoleReport(BaseModel):
    roles: List[RoleJustification]
    audit_summary: Optional[str] = Field(None, description="An audit summary of the operation.")

# --- Model for Query Generation ---
class AnsweredQuery(BaseModel):
    query: str = Field(..., description="The text of the user query.")
    answer: str = Field(..., description="The answer to the query, extracted verbatim from the source text.")

class QueriesByRole(BaseModel):
    role_name: str = Field(..., description="The corporate role these queries are for.")
    answered_queries: List[AnsweredQuery]

class AnsweredQueryReport(BaseModel):
    report: List[QueriesByRole]
    audit_summary: Optional[str] = Field(None, description="An audit summary of the operation.")

# --- Model for Tag Generation ---
class SourcedTag(BaseModel):
    tag_name: str = Field(..., description="The unique name of the tag, e.g., 'TYPE_POLICY'.")
    tag_purpose: str = Field(..., description="A detailed, semantic explanation of what this tag represents and when to use it.")
    source: str = Field(..., description="The exact query or text snippet that justifies the creation of this tag.")
    justification: str = Field(..., description="A concise explanation of why the source text justifies this specific tag.")

class SourcedTagList(BaseModel):
    tags: List[SourcedTag]
    audit_summary: Optional[str] = Field(None, description="An audit summary of the operation.")

# --- Models for Rule Extraction ---
class StructuredRule(BaseModel):
    rule_name: str = Field(..., description="A concise, descriptive, UPPER_SNAKE_CASE name for the rule (e.g., 'FEE_INCREASE_PLATINUM_CARD_2025').")
    rule_type: str = Field(..., description="The classification of the rule from the BFS Knowledge Base (e.g., 'FEE_ADJUSTMENT', 'ELIGIBILITY_CRITERIA').")
    description: str = Field(..., description="A one-sentence summary in plain English of what the rule does. This is used for semantic search.")
    effective_date: Optional[date] = Field(None, description="The date the rule becomes active, in YYYY-MM-DD format.")
    end_date: Optional[date] = Field(None, description="The date the rule expires, in YYYY-MM-DD format. Null if indefinite.")
    applies_to: Optional[List[str]] = Field(None, description="A list of entities this rule applies to (e.g., ['Platinum Rewards Card']).")
    condition: Optional[str] = Field(None, description="A plain English description of the condition that triggers the rule.")
    additional_parameters: Dict[str, Any] = Field(..., description="A machine-readable dictionary for all other specific parameters (e.g., {'max_ltv': 0.95, 'new_fee_usd': 550}).")

class SourcedRule(BaseModel):
    rule: StructuredRule = Field(..., description="The structured, machine-readable rule object conforming to the new schema.")
    source_text: str = Field(..., description="The exact verbatim sentence from the source document that defines this rule.")
    justification: str = Field(..., description="A clear explanation of why this text is a decision-governing rule.")

class SourcedRuleList(BaseModel):
    rules: List[SourcedRule]
    audit_summary: Optional[str] = Field(None, description="An audit summary of the rule extraction operation.")

class RetrievalQueryComponents(BaseModel):
    enhanced_query: str = Field(..., description="The enhanced, more detailed query for semantic search.")
    tag_purposes: List[str] = Field(..., description="A list of potential tag purposes or descriptions to search for in the master tag database.")
    rule_description: str = Field(..., description="A natural language description of a rule to search for in the master rule database.")
    rule_justification: Optional[str] = Field(None, description="The justification for why a rule filter is necessary to answer the query.")

# --- START: CORRECTED ORDER FOR RETRIEVAL MODELS ---

# Define the lightweight SourceNodeInfo first, as it is a dependency.
class SourceNodeInfo(BaseModel):
    """A lightweight reference to a source node, containing only the ID."""
    ref_doc_id: str = Field(..., description="The unique hash ID of the source chunk.")

# Now, define the FinalAnswer model which can safely reference SourceNodeInfo.
class FinalAnswer(BaseModel):
    """
    The final, structured output from the retrieval crew, containing the synthesized answer
    and a lightweight list of source node references.
    """
    answer: str = Field(..., description="The synthesized, final answer to the user's query, written in a clear and professional tone.")
    source_nodes: List[SourceNodeInfo] = Field(..., description="A list of lightweight references to the source nodes used to create the answer.")
    
# --- END: CORRECTED ORDER FOR RETRIEVAL MODELS --- 

class TemporalContext(BaseModel):
    """A model to hold time-based facts for the answering agent."""
    current_date: str = Field(..., description="The current date in YYYY-MM-DD format.")
    current_time_utc: str = Field(..., description="The current time in HH:MM:SS UTC format.")
    current_day_of_week: str = Field(..., description="The current day of the week (e.g., 'Monday').")
    current_week_of_year: int = Field(..., description="The current week number of the year (1-52).")
    current_year: int = Field(..., description="The current year.")
    current_financial_quarter: str = Field(..., description="The current financial quarter (e.g., 'Q1', 'Q2').")
# --- END: NEW MODEL FOR TEMPORAL CONTEXT ---