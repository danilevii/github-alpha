.PHONY: setup test lint phase-1 phase-2 phase-3 phase-4 demo lock-final-test
setup:
	python -m pip install -e ".[dev]"
test:
	python -m pytest
lint:
	python -m ruff check .
	python -m mypy src
phase-1:
	python -m src.cli phase-1
phase-2:
	python -m src.cli phase-2
phase-3:
	python -m src.cli phase-3
phase-4:
	python -m src.cli phase-4
demo:
	python -m src.cli demo
lock-final-test:
	python -m src.cli lock-final-test

