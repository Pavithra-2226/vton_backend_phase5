"""Process entrypoint. Run with:

    uvicorn vton_backend.main:app --host 0.0.0.0 --port 8000

or simply:

    python -m vton_backend.main
"""

from __future__ import annotations

import uvicorn

from vton_backend.api.app import create_app

app = create_app()


def run() -> None:
    uvicorn.run(
        "vton_backend.main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
    )


if __name__ == "__main__":
    run()
