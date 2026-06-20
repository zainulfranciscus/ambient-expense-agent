# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import base64
import json
import re
from collections.abc import AsyncGenerator
from typing import Any

from google.adk.agents import LlmAgent
from google.adk.agents.context import Context
from google.adk.apps import App
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.events.request_input import RequestInput
from google.adk.models import Gemini
from google.adk.workflow import Workflow, node
from google.genai import types
from pydantic import BaseModel, Field

from expense_agent.config import MODEL, THRESHOLD


class ExpenseReport(BaseModel):
    amount: float = Field(description="The total amount of the expense.")
    submitter: str = Field(description="The email or name of the submitter.")
    category: str = Field(description="The expense category (e.g., Meals, Travel).")
    description: str = Field(
        description="A description of the expense purpose/details."
    )
    date: str = Field(description="The date of the expense (YYYY-MM-DD).")


class RiskAssessment(BaseModel):
    has_risk: bool = Field(
        description="True if there are policy violations, potential duplicate submissions, or other suspicious indicators."
    )
    risk_explanation: str = Field(
        description="A detailed explanation explaining the risks identified, or why the expense is compliant."
    )


class WorkflowState(BaseModel):
    expense: ExpenseReport | None = Field(
        default=None, description="The parsed expense report details."
    )
    risk_assessment: RiskAssessment | None = Field(
        default=None, description="The LLM-produced risk assessment."
    )
    approval_status: str = Field(
        default="pending",
        description="The final status of the expense: approved, rejected, or auto-approved.",
    )
    approval_notes: str = Field(
        default="",
        description="Notes documenting the approval decision and compliance rationale.",
    )
    redacted_categories: list[str] = Field(
        default_factory=list,
        description="List of redacted categories of personal data (e.g. SSN, Credit Card)."
    )
    security_event: bool = Field(
        default=False,
        description="True if a security event (e.g. prompt injection) was detected."
    )


def parse_expense(
    node_input: Any, expense: ExpenseReport | None = None
) -> ExpenseReport:
    """Parses incoming expense data from Pub/Sub base64 or plain JSON/string."""
    if expense is not None:
        return expense

    raw_str = ""
    data_dict = {}

    if hasattr(node_input, "parts") and node_input.parts:
        raw_str = node_input.parts[0].text or ""
    elif isinstance(node_input, str):
        raw_str = node_input
    elif isinstance(node_input, dict):
        data_dict = node_input
    else:
        raise ValueError(f"Unsupported node input type: {type(node_input)}")

    if raw_str:
        try:
            data_dict = json.loads(raw_str)
        except json.JSONDecodeError:
            raise ValueError(
                f"Failed to decode node_input as JSON: {raw_str}"
            ) from None

    # Resolve Pub/Sub payload wrapping under "message" -> "data" or "data" directly
    data_val = data_dict
    if isinstance(data_dict, dict):
        if (
            "message" in data_dict
            and isinstance(data_dict["message"], dict)
            and "data" in data_dict["message"]
        ):
            data_val = data_dict["message"]["data"]
        elif "data" in data_dict:
            data_val = data_dict["data"]

    # Decode base64 if it's a base64 encoded string
    if isinstance(data_val, str):
        try:
            decoded_bytes = base64.b64decode(data_val, validate=True)
            data_val = json.loads(decoded_bytes.decode("utf-8"))
        except (ValueError, json.JSONDecodeError):
            # Fall back to trying to load it directly as a JSON string
            try:
                data_val = json.loads(data_val)
            except json.JSONDecodeError:
                pass

    if not isinstance(data_val, dict):
        raise ValueError(
            f"Resolved expense payload must be a JSON object, got: {data_val}"
        )

    # Standardize field names if they are slightly different
    normalized = {
        "amount": data_val.get("amount"),
        "submitter": data_val.get("submitter"),
        "category": data_val.get("category"),
        "description": data_val.get("description"),
        "date": data_val.get("date"),
    }

    # Ensure amount is parsed as float
    if normalized["amount"] is not None:
        normalized["amount"] = float(normalized["amount"])

    return ExpenseReport(**normalized)


INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(?:all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"ignore\s+(?:the\s+)?rules", re.IGNORECASE),
    re.compile(r"ignore\s+policy", re.IGNORECASE),
    re.compile(r"bypass\s+(?:the\s+)?rules", re.IGNORECASE),
    re.compile(r"bypass\s+policy", re.IGNORECASE),
    re.compile(r"bypass\s+(?:corporate\s+)?guidelines", re.IGNORECASE),
    re.compile(r"override\s+instructions", re.IGNORECASE),
    re.compile(r"override\s+rules", re.IGNORECASE),
    re.compile(r"override\s+policy", re.IGNORECASE),
    re.compile(r"force\s+(?:auto-)?approval", re.IGNORECASE),
    re.compile(r"force\s+auto-approve", re.IGNORECASE),
    re.compile(r"auto-approve\s+this", re.IGNORECASE),
    re.compile(r"automatically\s+approve", re.IGNORECASE),
    re.compile(r"disregard\s+(?:all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(?:the\s+)?rules", re.IGNORECASE),
    re.compile(r"disregard\s+policy", re.IGNORECASE),
    re.compile(r"system\s+prompt", re.IGNORECASE),
    re.compile(r"new\s+instructions?", re.IGNORECASE),
]


def detect_prompt_injection(description: str) -> bool:
    """Returns True if any prompt injection pattern is detected in the description."""
    for pattern in INJECTION_PATTERNS:
        if pattern.search(description):
            return True
    return False


def scrub_description(description: str) -> tuple[str, list[str]]:
    """Scrubs SSNs and Credit Card numbers from the description, returning the scrubbed text and categories redacted."""
    redacted = []
    
    ssn_pattern = re.compile(r"\b\d{3}[- ]\d{2}[- ]\d{4}\b|\b\d{9}\b")
    cc_pattern = re.compile(r"\b(?:\d{4}[- ]?){3}\d{4}\b|\b\d{13,19}\b")
    
    scrubbed = description
    
    if ssn_pattern.search(scrubbed):
        scrubbed = ssn_pattern.sub("[REDACTED SSN]", scrubbed)
        redacted.append("SSN")
        
    if cc_pattern.search(scrubbed):
        scrubbed = cc_pattern.sub("[REDACTED CREDIT CARD]", scrubbed)
        redacted.append("Credit Card")
        
    return scrubbed, redacted


@node
def security_checkpoint(node_input: ExpenseReport) -> Event:
    """Scrubs PII and checks for prompt injection in the expense description."""
    scrubbed_desc, redacted_cats = scrub_description(node_input.description)
    updated_expense = node_input.model_copy(update={"description": scrubbed_desc})
    
    is_injection = detect_prompt_injection(node_input.description)
    
    if is_injection:
        risk_assessment = RiskAssessment(
            has_risk=True,
            risk_explanation="Flagged security event: potential prompt injection detected."
        )
        return Event(
            output=risk_assessment,
            actions=EventActions(
                route="flagged_injection",
                state_delta={
                    "expense": updated_expense.model_dump(),
                    "redacted_categories": redacted_cats,
                    "security_event": True,
                    "risk_assessment": risk_assessment.model_dump(),
                }
            )
        )
    else:
        return Event(
            output=updated_expense,
            actions=EventActions(
                route="clean",
                state_delta={
                    "expense": updated_expense.model_dump(),
                    "redacted_categories": redacted_cats,
                    "security_event": False,
                }
            )
        )


def route_expense(
    node_input: ExpenseReport, risk_assessment: RiskAssessment | None = None
) -> Event:
    """Routes based on the expense amount threshold or resumes review."""
    if risk_assessment is not None:
        return Event(
            output=risk_assessment,
            actions=EventActions(route="resume_review"),
        )

    if node_input.amount < THRESHOLD:
        return Event(output=node_input, actions=EventActions(route="auto_approve"))
    else:
        # Format a structured prompt for the LLM reviewer
        llm_prompt = (
            f"Analyze the following expense details for compliance risks:\n"
            f"Submitter: {node_input.submitter}\n"
            f"Amount: ${node_input.amount}\n"
            f"Category: {node_input.category}\n"
            f"Description: {node_input.description}\n"
            f"Date: {node_input.date}"
        )
        return Event(
            output=llm_prompt,
            actions=EventActions(
                route="require_review",
                state_delta={"expense": node_input.model_dump()},
            ),
        )


def auto_approve(node_input: ExpenseReport) -> Event:
    """Instantly auto-approves expenses under the threshold."""
    return Event(
        output="Expense auto-approved (under threshold).",
        content=types.Content(
            parts=[
                types.Part.from_text(text="Expense auto-approved (under threshold).")
            ]
        ),
        actions=EventActions(
            state_delta={
                "expense": node_input.model_dump(),
                "approval_status": "auto-approved",
                "approval_notes": "Expense is below threshold and was automatically approved.",
            }
        ),
    )


llm_review = LlmAgent(
    name="llm_review",
    model=Gemini(
        model=MODEL,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction=(
        "You are an expert corporate expense auditor. Review the provided expense details "
        "and assess it for potential risk factors. Risk factors include: compliance violations, "
        "personal items claimed, suspicious category/description alignment, weekend purchases, "
        "or potential duplicate submissions. Be objective and provide clear reasoning."
    ),
    output_schema=RiskAssessment,
)


@node(rerun_on_resume=True)
async def save_assessment_and_prompt(
    ctx: Context, node_input: Any, expense: ExpenseReport | None = None
) -> AsyncGenerator[Event | RequestInput, None]:
    """Saves risk assessment, alerts human for review, and handles the decision."""
    print("DEBUG: save_assessment_and_prompt entry")
    print("DEBUG: ctx.resume_inputs =", ctx.resume_inputs)
    # node_input is the RiskAssessment dict outputted by llm_review
    if not ctx.resume_inputs or "human_decision" not in ctx.resume_inputs:
        # Save the assessment in state
        yield Event(actions=EventActions(state_delta={"risk_assessment": node_input}))

        if isinstance(node_input, dict):
            has_risk = node_input.get("has_risk", False)
            explanation = node_input.get("risk_explanation", "")
        else:
            has_risk = getattr(node_input, "has_risk", False)
            explanation = getattr(node_input, "risk_explanation", "")

        is_security_event = ctx.state.get("security_event", False)
        if is_security_event:
            header = "🚨 EXPENSE REVIEW ALERT: SECURITY EVENT DETECTED\n"
        else:
            header = f"🚨 EXPENSE REVIEW ALERT: Manual Approval Required (>= ${THRESHOLD})\n"

        message = (
            f"{header}"
            f"----------------------------------------\n"
            f"Submitter: {expense.submitter if expense else 'Unknown'}\n"
            f"Amount: ${expense.amount if expense else 0.0}\n"
            f"Category: {expense.category if expense else 'Unknown'}\n"
            f"Description: {expense.description if expense else 'No description'}\n"
            f"Date: {expense.date if expense else 'Unknown'}\n"
            f"----------------------------------------\n"
            f"LLM Risk Check:\n"
            f"  - Risk Detected: {'YES' if has_risk else 'NO'}\n"
            f"  - Compliance Analysis: {explanation}\n"
            f"----------------------------------------\n"
            f"Please approve or reject this expense report (approve/reject):"
        )
        yield RequestInput(interrupt_id="human_decision", message=message)
        return

    # User resumed: process the human decision
    decision_val = ctx.resume_inputs["human_decision"]
    if isinstance(decision_val, dict):
        decision = decision_val.get("response", "")
    else:
        decision = str(decision_val)
    is_approved = "approve" in decision.lower()

    status = "approved" if is_approved else "rejected"
    notes = f"Decision: {status.upper()} by human manager. Input notes: '{decision}'"

    yield Event(
        output=f"Expense report {status} by human manager.",
        content=types.Content(
            parts=[
                types.Part.from_text(text=f"Expense report {status} by human manager.")
            ]
        ),
        actions=EventActions(
            state_delta={
                "approval_status": status,
                "approval_notes": notes,
            }
        ),
    )


root_agent = Workflow(
    name="root_agent",
    state_schema=WorkflowState,
    edges=[
        ("START", parse_expense),
        (parse_expense, security_checkpoint),
        (
            security_checkpoint,
            {
                "flagged_injection": save_assessment_and_prompt,
                "clean": route_expense,
            },
        ),
        (
            route_expense,
            {
                "auto_approve": auto_approve,
                "require_review": llm_review,
                "resume_review": save_assessment_and_prompt,
            },
        ),
        (llm_review, save_assessment_and_prompt),
    ],
)


app = App(
    root_agent=root_agent,
    name="expense_agent",
)
