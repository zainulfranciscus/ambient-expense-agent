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

.PHONY: install playground serve generate-traces grade

install:
	agents-cli install

playground:
	agents-cli playground

serve:
	uv run python -m expense_agent.agent_runtime_app

generate-traces:
	uv run python tests/eval/generate_traces.py

grade:
	agents-cli eval grade --config tests/eval/eval_config.yaml --traces artifacts/traces/generated_traces.json


