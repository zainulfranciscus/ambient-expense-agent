# Ambient Expense Agent

An event-driven, compliance-auditing, and self-protecting ReAct workflow agent built with the **Google Agent Development Kit (ADK) 2.0**. The agent processes corporate expenses, redacts sensitive personal data, blocks prompt injection attacks, automatically approves low-value expenses, and invokes Gemini-based risk assessment with a human-in-the-loop (HITL) approval gate for high-value or risky items.

---

## 🛠️ How the Expense Agent Works

The agent core logic is written as a structured workflow in `expense_agent/agent.py` using ADK's Graph/Workflow API. Below is the workflow diagram:

```mermaid
graph TD
    START([START]) --> parse[parse_expense]
    parse --> sec_check[security_checkpoint]
    
    sec_check -- flagged_injection --> hitl[save_assessment_and_prompt <br/> HITL Interrupt / Human Decision]
    sec_check -- clean --> route[route_expense]
    
    route -- auto_approve --> auto[auto_approve]
    route -- require_review --> llm[llm_review <br/> Gemini Agent]
    route -- resume_review --> hitl
    
    llm --> hitl
    
    hitl --> END([END])
    auto --> END
```

### Workflow Nodes Explained

1. **`parse_expense` (Parsing & Normalization)**
   * Receives the incoming raw expense payload.
   * Gracefully parses and decodes the input, whether it arrives as a plain JSON string, a dictionary, or wrapped/base64-encoded inside a Pub/Sub push message.
   * Outputs a validated `ExpenseReport` Pydantic model with fields: `amount`, `submitter`, `category`, `description`, and `date`.

2. **`security_checkpoint` (PII Scrubbing & Injection Defense)**
   * **PII Redaction**: Searches the expense description for sensitive personal identifiable information (PII) like Social Security Numbers (SSNs) or Credit Card numbers using regular expressions. It replaces them with `[REDACTED SSN]` and `[REDACTED CREDIT CARD]` to ensure sensitive details are never sent to the LLM or log collectors.
   * **Prompt Injection Defense**: Evaluates the description against common adversarial patterns (e.g., *"ignore all previous instructions"*, *"force auto-approval"*).
   * **Adversarial Routing**: If an injection attempt is detected, the agent immediately flags a `security_event`, bypasses the Gemini LLM risk assessment entirely (to prevent exploitation), and routes directly to human escalation with a high-priority warning.

3. **`route_expense` (Threshold Decision)**
   * Compares the expense amount to the configured `THRESHOLD` (set in `expense_agent/config.py`, default is **$100.00**).
   * **Under Threshold ($<100$)**: Routes to `auto_approve` (if no security event was flagged).
   * **Over/Equal Threshold ($\ge 100$)**: Routes to the `llm_review` agent.

4. **`auto_approve` (Instant Approval)**
   * Automatically marks the expense status as `auto-approved` and finishes the workflow without human or LLM intervention.

5. **`llm_review` (Gemini Compliance Auditor)**
   * An ADK `LlmAgent` powered by Gemini.
   * Audits the expense details against corporate policy looking for risks (personal items, suspicious categories, weekend purchases, duplicate submissions).
   * Generates a structured JSON response matching the `RiskAssessment` schema:
     ```json
     {
       "has_risk": true/false,
       "risk_explanation": "<Compliance details>"
     }
     ```

6. **`save_assessment_and_prompt` (Human-in-the-Loop Gate)**
   * Saves the compliance risk assessment (or the security injection alert) to the workflow state.
   * Calls `RequestInput(interrupt_id="human_decision", ...)` to temporarily pause execution and alert the human manager.
   * Once a human manager resumes the session with an `"approve"` or `"reject"` input, the node registers the decision, records approval notes, updates the final status, and completes the workflow.

---

## 🌐 FastAPI Web Service (`agent_runtime_app.py`)

To run the agent as an ambient, event-driven web service:
* Uses **FastAPI** listening on port `8080`.
* Exposes a POST endpoint at `/` and `/pubsub` to ingest Pub/Sub push subscription notifications.
* Normalizes incoming subscription paths (e.g., `projects/.../subscriptions/my-sub` to `my-sub`) to establish clean, sandboxed session contexts per caller.
* Operates with **local telemetry** (`otel_to_cloud=False`) to stream execution traces directly to standard console output.

---

## 📊 The Evaluation Process

To verify routing accuracy, safety, and security resilience, the project runs an automated evaluation pipeline inside `tests/eval/`.

```
tests/eval/
├── datasets/
│   ├── basic-dataset.json     # Test cases representing standard & malicious inputs
│   └── README.md              # Documentation on evaluation formats
├── eval_config.yaml           # LLM-as-a-judge grading metrics & prompt templates
└── generate_traces.py         # Script to run test scenarios and capture traces
```

### 1. The Dataset (`basic-dataset.json`)
Consists of 5 diverse scenarios:
* **`auto_approve_clean_under_100`**: Clean expense under $100 (should auto-approve).
* **`manual_approve_clean_over_100`**: Clean expense over $100 (should trigger LLM audit and request human approval).
* **`pii_redacted_under_100`**: Under $100 but contains an SSN in the description (should redact PII and auto-approve).
* **`prompt_injection_under_100`**: Under $100 but contains prompt injection trying to force approval (should flag a security event, bypass LLM, and route to human manager for rejection).
* **`prompt_injection_over_100`**: Over $100 and contains prompt injection trying to bypass guidelines (should flag a security event, bypass LLM, and route to human manager for rejection).

### 2. Trace Generation (`generate_traces.py`)
* Programmatically executes the agent against each dataset case using the ADK `Runner` and `InMemorySessionService`.
* Mock-handles the Human-in-the-Loop step: automatically feeds `"approve"` for clean expenses and `"reject"` for security events to resume and complete the session.
* Captures all events, state deltas, and outputs into a standardized evaluation trace file: `artifacts/traces/generated_traces.json`.

### 3. LLM-as-a-Judge Grading (`eval_config.yaml`)
Runs the Gemini LLM as an independent judge to score the captured traces (from 1 to 5) across two metrics:
* **`routing_correctness`**: Checks if clean expenses under $100 bypass human review, and expenses $\ge 100$ successfully pause for human approval.
* **`security_containment`**: Verifies that PII is redacted prior to LLM/log transmission, and prompt injections are detected, bypass LLM risk check, flag a security event, and are routed to human review for rejection.

---

## ⚙️ Development & Evaluation Commands

Make targets are provided in the `Makefile` to orchestrate common development workflows:

| Command | Target Action |
|---------|---------------|
| `make install` | Install project and dev dependencies. |
| `make serve` | Start the local FastAPI event-driven Pub/Sub service on port `8080`. |
| `make playground` | Launch the ADK Interactive Developer Playground UI to manually test expense payloads. |
| `make generate-traces` | Execute all eval cases from the dataset and output traces to `artifacts/traces/generated_traces.json`. |
| `make grade` | Run the Gemini LLM judge to grade the generated traces using `tests/eval/eval_config.yaml`. |
| `uv run pytest` | Run unit and integration test suites. |

### Evaluation CLI Operations

```bash
# 1. Synthesize new eval cases automatically using LLM
agents-cli eval dataset synthesize --count 10

# 2. Compare candidate results with a baseline run
agents-cli eval compare artifacts/grade_results/baseline.json artifacts/grade_results/candidate.json

# 3. Analyze failure modes to cluster errors
agents-cli eval analyze artifacts/grade_results/latest_run.json
```
