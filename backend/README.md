# GhSL Retrieval Backend

This directory hosts the FastAPI service that exposes real-time sign sentence retrieval backed by the exported ONNX encoder and cached reference embeddings.

## Quickstart

1. Activate the prepared environment:

   ```bash
   conda activate signtalk_env
   ```

2. Install runtime dependencies if needed:

   ```bash
   pip install -r backend/requirements.txt
   ```

3. Launch the API with uvicorn:

   ```bash
   python -m backend.app
   ```

The service listens on `0.0.0.0:8000` by default. Override the host/port by exporting `HOST` or `PORT` before launching.

## API Surface

- `GET /healthz` — lightweight health check; returns serving provider (CPU/GPU).
- `GET /v1/config` — exposes sequence length, feature dimension, default top-k.
- `POST /v1/inference` — accepts a list of MediaPipe feature vectors and returns the top matches with similarity and confidence scores.
- `GET /v1/samples/random` — returns random reference metadata (sentence, category, video filename) for guided practice flows.
- `GET /videos/{filename}` — streams the underlying reference video (MP4) for the provided filename; useful for frontend playback.

Refer to `backend/app/schemas.py` for the full request/response models.
