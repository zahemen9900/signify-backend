from __future__ import annotations

import os

import uvicorn


def main() -> None:
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    reload_flag = os.getenv("UVICORN_RELOAD", "false").lower() in {"1", "true", "yes"}
    uvicorn.run("backend.app.main:app", host=host, port=port, reload=reload_flag)


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    main()
