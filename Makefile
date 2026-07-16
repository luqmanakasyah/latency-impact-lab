PYTHON := .venv/bin/python
PIP := .venv/bin/pip
CLI := .venv/bin/latency-lab

.PHONY: setup test lint typecheck demo benchmark cpp-benchmark clean

setup:
	python3 -m venv .venv
	$(PIP) install -U pip
	$(PIP) install --require-hashes -r requirements.lock
	$(PIP) install -e . --no-deps

test:
	$(PYTHON) -m pytest -q -W error::DeprecationWarning --cov=latency_lab --cov-report=term-missing

lint:
	.venv/bin/ruff check .
	.venv/bin/ruff format --check .

typecheck:
	.venv/bin/mypy src

demo:
	mkdir -p data/sample data/experiments reports
	$(CLI) generate-synthetic --rows 50000 --seed 42 --output data/sample/events.parquet
	$(CLI) experiment --input data/sample/events.parquet --output data/experiments/results.parquet --delays 0,0.5,1,2,5,10 --stride 10
	$(CLI) analyse --input data/experiments/results.parquet --output reports/summary.json
	$(CLI) report --input data/experiments/results.parquet --summary reports/summary.json --output reports/research_report.html

benchmark:
	$(PYTHON) benchmarks/benchmark_polars.py --rows 1000000 --output benchmarks/results.json

cpp-benchmark:
	mkdir -p build benchmarks
	g++ -std=c++20 -O3 -pthread -Wall -Wextra -Werror cpp/udp_replay.cpp cpp/book_parser.cpp -o build/udp_replay
	./build/udp_replay 100000 | tee benchmarks/udp_results.json

clean:
	rm -rf data/experiments data/raw reports/research_report.html build .coverage htmlcov
