# FILE: clarityagent/src/clarityagent/models/models.py
# (This code will be added to your existing models.py file)

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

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

# --- Model for Tag Generation (used by analytical agents) ---
class SourcedTag(BaseModel):
    tag_name: str = Field(..., description="The unique name of the tag, e.g., 'TYPE_POLICY'.")
    tag_purpose: str = Field(..., description="A detailed, semantic explanation of what this tag represents and when to use it.")
    source: str = Field(..., description="The exact query or text snippet from the source document that justifies the creation of this tag.")
    justification: str = Field(..., description="A concise explanation of why the source text justifies this specific tag.")

class SourcedTagList(BaseModel):
    tags: List[SourcedTag]
    audit_summary: Optional[str] = Field(None, description="An audit summary of the operation.")

# --- NEW MODELS FOR RULE EXTRACTION ---
class StructuredRule(BaseModel):
    rule_name: str = Field(..., description="A concise, descriptive name for the rule, e.g., 'PLATINUM_CARD_FEE_2026_H1'.")
    rule_type: str = Field(..., description="A category for the rule, e.g., 'FEE_ADJUSTMENT', 'ELIGIBILITY_CRITERIA'.")
    parameters: Dict[str, Any] = Field(..., description="A machine-readable dictionary of the rule's parameters, e.g., {'fee_usd': 250, 'effective_date': '2026-03-01'}.")
    
class SourcedRule(BaseModel):
    rule: StructuredRule = Field(..., description="The structured, machine-readable rule object.")
    source_text: str = Field(..., description="The exact verbatim sentence or text snippet from the source document that defines this rule.")
    justification: str = Field(..., description="A clear explanation of why this text is considered a long-term, decision-governing rule relevant to BFS operations.")

class SourcedRuleList(BaseModel):
    rules: List[SourcedRule]
    audit_summary: Optional[str] = Field(None, description="An audit summary of the rule extraction operation.")