.PHONY: install data mlflow index ui api mcp test eval
install: ; uv sync && cd frontend && npm install && npm run build
data:    ; uv run python scripts/build_data.py && uv run python scripts/build_eval.py
mlflow:  ; uv run mlflow server --port 5001 --backend-store-uri sqlite:///storage/mlflow.db --artifacts-destination ./storage/mlartifacts --serve-artifacts
index:   ; uv run python -m career_pilot.ingest
api:     ; uv run uvicorn career_pilot.api.main:app --port 8010
mcp:     ; uv run python -m career_pilot.mcp.server --http 8766
ui:      ; cd frontend && npm run dev
test:    ; uv run pytest -q
eval:    ; uv run python scripts/build_eval.py
