.PHONY: setup lint clean test help

help:
	@echo "gcsca — DoD contract analysis"
	@echo ""
	@echo "Targets:"
	@echo "  setup      Sync dependencies via uv"
	@echo "  lint       Check code with ruff"
	@echo "  clean      Remove Python caches and build artifacts"
	@echo "  test       Run tests (if implemented)"

setup:
	uv sync

lint:
	uv run ruff check src/ scripts/

clean:
	find . -type d -name __pycache__ -exec rm -r {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -r {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	rm -rf .ruff_cache

test:
	@echo "Tests not yet implemented."
