.PHONY: install mlflow index ui api test
install: ; uv sync && cd frontend && npm install && npm run build
mlflow:  ; uv run mlflow server --port 5001 --backend-store-uri sqlite:///storage/mlflow.db --artifacts-destination ./storage/mlartifacts --serve-artifacts
index:   ; uv run python -m agentic_rag.ingest
api:     ; uv run uvicorn agentic_rag.api.main:app --port 8000
ui:      ; cd frontend && npm run dev
test:    ; uv run pytest -q
