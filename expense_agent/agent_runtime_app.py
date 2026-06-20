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
import logging
import os
from typing import Any

import uvicorn
import vertexai
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from google.adk.artifacts import GcsArtifactService, InMemoryArtifactService
from pydantic import BaseModel
from vertexai.agent_engines.templates.adk import AdkApp

from expense_agent.agent import app as adk_app
from expense_agent.app_utils.telemetry import setup_telemetry
from expense_agent.app_utils.typing import Feedback

# Disable Cloud Telemetry / set otel_to_cloud=False
os.environ["GOOGLE_CLOUD_AGENT_ENGINE_ENABLE_TELEMETRY"] = "false"

# Configure standard Python logging for console logs
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# Load environment variables from .env file at runtime
load_dotenv()


class AgentEngineApp(AdkApp):
    def set_up(self) -> None:
        """Initialize the agent engine app with logging and telemetry."""
        self.is_integration_test = os.environ.get("INTEGRATION_TEST") == "TRUE"
        if not self.is_integration_test:
            try:
                vertexai.init()
            except Exception:
                pass
            setup_telemetry()
        super().set_up()
        
        # Use standard Python logging for console logs, bypass Google Cloud Logging
        self.logger = None
        
        if gemini_location and not self.is_integration_test:
            os.environ["GOOGLE_CLOUD_LOCATION"] = gemini_location

    def register_feedback(self, feedback: dict[str, Any]) -> None:
        """Collect and log feedback."""
        feedback_obj = Feedback.model_validate(feedback)
        logging.info(f"Feedback received: {feedback_obj.model_dump()}")

    def register_operations(self) -> dict[str, list[str]]:
        """Registers the operations of the Agent."""
        operations = super().register_operations()
        operations[""] = [*operations.get("", []), "register_feedback"]
        return operations

    def clone(self) -> "AgentEngineApp":
        """Returns a clone of the Agent Runtime application."""
        return self


gemini_location = os.environ.get("GOOGLE_CLOUD_LOCATION")
logs_bucket_name = os.environ.get("LOGS_BUCKET_NAME")
agent_runtime = AgentEngineApp(
    app=adk_app,
    artifact_service_builder=lambda: (
        GcsArtifactService(bucket_name=logs_bucket_name)
        if logs_bucket_name
        else InMemoryArtifactService()
    ),
)

# Set up local web service using FastAPI
app = FastAPI(title="Ambient Expense Agent Service")


class PubSubMessage(BaseModel):
    data: str
    attributes: dict[str, str] | None = None
    messageId: str | None = None
    publishTime: str | None = None


class PubSubPayload(BaseModel):
    message: PubSubMessage
    subscription: str | None = None


@app.post("/")
@app.post("/pubsub")
async def handle_pubsub(payload: PubSubPayload):
    try:
        # 1. Decode base64 message data
        try:
            decoded_data = base64.b64decode(payload.message.data).decode("utf-8")
        except Exception as e:
            logger.error(f"Failed to decode base64 data: {e}")
            raise HTTPException(status_code=400, detail="Invalid base64 encoded data")

        # 2. Normalize subscription path to a short name
        subscription = payload.subscription or "pubsub-caller"
        if "/" in subscription:
            normalized_sub = subscription.split("/")[-1]
        else:
            normalized_sub = subscription

        logger.info(f"Received Pub/Sub message from subscription: {normalized_sub}")
        logger.info(f"Message data: {decoded_data}")

        # Ensure agent_runtime is initialized
        if not agent_runtime._tmpl_attrs.get("runner"):
            agent_runtime.set_up()

        # 3. Feed the decoded message into the workflow
        events = []
        async for event in agent_runtime.async_stream_query(
            message=decoded_data,
            user_id=normalized_sub,
        ):
            events.append(event)
            logger.info(f"Agent event: {event}")

        return {"status": "success", "processed_events": len(events)}
    except Exception as e:
        logger.exception("Error processing Pub/Sub message")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run("expense_agent.agent_runtime_app:app", host="0.0.0.0", port=8080, reload=False)
