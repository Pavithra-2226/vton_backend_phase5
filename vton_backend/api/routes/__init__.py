"""API route modules.

`health.py` ships with the foundation. Business routes (e.g.
`try_on.py` handling POST /api/v1/try-on) are added later, each exposing an
`APIRouter` that `api/app.py` includes — no changes to existing routers
required.
"""
