PY := python3

.PHONY: install test demo

install:
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest -q

demo:
	$(PY) scripts/agent_loop_demo.py
	$(PY) scripts/json_tools_demo.py
	$(PY) scripts/memory_demo.py
	$(PY) scripts/rag_agent_demo.py
	$(PY) scripts/plan_and_execute_demo.py
	$(PY) scripts/resilience_demo.py
