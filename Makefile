.PHONY: setup web update kaggle check

setup:   ## install everything
	uv sync

web:     ## open the app at http://localhost:8000
	@echo "Open http://localhost:8000 (Ctrl+C to stop)"
	@python3 -m http.server 8000 --bind 127.0.0.1 --directory web

update:  ## download new results and rebuild the forecast
	uv run uclsim update

kaggle:  ## rebuild the Kaggle dataset folder
	uv run uclsim kaggle

check:   ## lint and test
	uv run ruff check . && uv run ruff format --check . && uv run pytest -q
