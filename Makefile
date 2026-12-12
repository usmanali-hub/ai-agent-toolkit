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
