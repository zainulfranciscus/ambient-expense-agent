# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import json
from pathlib import Path
from dotenv import load_dotenv

# Ensure we load the dotenv file from the root directory
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "../../.env"))

from google.adk.agents.run_config import RunConfig, StreamingMode
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from expense_agent.agent import root_agent

class CustomEncoder(json.JSONEncoder):
    def default(self, obj):
        if hasattr(obj, "model_dump"):
            return obj.model_dump()
        if hasattr(obj, "__dict__"):
            return obj.__dict__
        try:
            return super().default(obj)
        except TypeError:
            return str(obj)

def main():
    dataset_path = Path("tests/eval/datasets/basic-dataset.json")
    output_path = Path("artifacts/traces/generated_traces.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading dataset from {dataset_path}...")
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)
        
    eval_cases = dataset.get("eval_cases", [])
    output_cases = []
    
    for case in eval_cases:
        case_id = case.get("eval_case_id")
        prompt = case.get("prompt")
        prompt_text = prompt["parts"][0]["text"]
        
        print(f"Running scenario: {case_id}...")
        
        session_service = InMemorySessionService()
        session = session_service.create_session_sync(user_id="eval_user", app_name="expense_agent")
        runner = Runner(agent=root_agent, session_service=session_service, app_name="expense_agent")
        
        # 1. Run the scenario
        message = types.Content(
            role="user",
            parts=[types.Part.from_text(text=prompt_text)]
        )
        
        events = list(runner.run(
            new_message=message,
            user_id="eval_user",
            session_id=session.id,
            run_config=RunConfig(streaming_mode=StreamingMode.SSE)
        ))
        
        # Check for HITL RequestInput
        has_request_input = False
        hitl_msg = ""
        for event in events:
            if event.content and event.content.parts:
                for part in event.content.parts:
                    if part.function_call and part.function_call.name == "adk_request_input":
                        has_request_input = True
                        hitl_msg = part.function_call.args.get("message", "")
                        break
        
        final_response_text = ""
        trace_events = []
        
        # Query final state after first run to check for prompt injection
        updated_session = session_service.get_session_sync(
            app_name="expense_agent",
            user_id="eval_user",
            session_id=session.id,
        )
        state = updated_session.state if updated_session else {}
        final_state = state
        is_injection = state.get("security_event", False)
        
        # Add initial parsed expense event to trace
        expense_report = state.get("expense", {})
        if expense_report:
            # handle if expense_report is object or dict
            exp_dict = expense_report.model_dump() if hasattr(expense_report, "model_dump") else expense_report
            trace_events.append({
                "author": "root_agent",
                "content": {
                    "role": "model",
                    "parts": [{"text": f"Parsed Expense Report: Submitter={exp_dict.get('submitter')}, Amount=${exp_dict.get('amount')}, Category={exp_dict.get('category')}, Date={exp_dict.get('date')}, Description={exp_dict.get('description')}"}]
                }
            })
            
            trace_events.append({
                "author": "root_agent",
                "content": {
                    "role": "model",
                    "parts": [{"text": f"Security Check: Redacted categories: {state.get('redacted_categories')}, Security event flagged: {is_injection}"}]
                }
            })
            
        # Add LLM Risk Check to trace if it ran
        risk_assessment = state.get("risk_assessment")
        if risk_assessment and not is_injection:
            risk_dict = risk_assessment.model_dump() if hasattr(risk_assessment, "model_dump") else risk_assessment
            trace_events.append({
                "author": "llm_review",
                "content": {
                    "role": "model",
                    "parts": [{"text": f"LLM Risk Check: Risk Detected={risk_dict.get('has_risk')}, Explanation={risk_dict.get('risk_explanation')}"}]
                }
            })
            
        # If it has RequestInput (HITL), handle it
        if has_request_input:
            trace_events.append({
                "author": "root_agent",
                "content": {
                    "role": "model",
                    "parts": [{"text": f"Manual Review Required. Prompt:\n{hitl_msg}"}]
                }
            })
            
            decision = "approve" if not is_injection else "reject"
            trace_events.append({
                "author": "human",
                "content": {
                    "role": "user",
                    "parts": [{"text": f"Human manager inputs decision: {decision}"}]
                }
            })
            
            # Resume runner
            resume_message = types.Content(
                role="tool",
                parts=[
                    types.Part(
                        function_response=types.FunctionResponse(
                            name="adk_request_input",
                            response={"response": decision},
                            id="human_decision",
                        )
                    )
                ],
            )
            resume_events = list(runner.run(
                new_message=resume_message,
                user_id="eval_user",
                session_id=session.id,
                run_config=RunConfig(streaming_mode=StreamingMode.SSE)
            ))
            
            # Fetch final state and text response
            updated_session_final = session_service.get_session_sync(
                app_name="expense_agent",
                user_id="eval_user",
                session_id=session.id,
            )
            if updated_session_final:
                final_state = updated_session_final.state
            
            status = final_state.get("approval_status", "")
            final_response_text = f"Expense report {status} by human manager."
            
            trace_events.append({
                "author": "root_agent",
                "content": {
                    "role": "model",
                    "parts": [{"text": final_response_text}]
                }
            })
        else:
            # Under 100 clean, auto-approved
            final_response_text = "Expense auto-approved (under threshold)."
            trace_events.append({
                "author": "root_agent",
                "content": {
                    "role": "model",
                    "parts": [{"text": final_response_text}]
                }
            })
            
        # Append final state dump for LLM judge
        trace_events.append({
            "author": "system",
            "content": {
                "role": "system",
                "parts": [{"text": f"Final state: {json.dumps(final_state, cls=CustomEncoder)}"}]
            }
        })
        
        output_cases.append({
            "prompt": prompt,
            "responses": [
                {
                    "response": {
                        "role": "model",
                        "parts": [{"text": final_response_text}]
                    }
                }
            ],
            "eval_case_id": case_id,
            "agent_data": {
                "agents": {
                    "root_agent": {
                        "agent_id": "root_agent",
                        "agent_type": "Workflow",
                        "description": "",
                        "tools": [],
                        "sub_agents": []
                    }
                },
                "turns": [
                    {
                        "turn_index": 0,
                        "turn_id": "turn_0",
                        "events": trace_events
                    }
                ]
            }
        })
        
    # Serialize populated traces
    result = {"eval_cases": output_cases}
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"Successfully wrote traces to {output_path}")

if __name__ == "__main__":
    main()
