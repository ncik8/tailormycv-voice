"""WSGI entry point for production (Railway gunicorn)."""
from app import app

if __name__ == "__main__":
    import os
    port = int(os.getenv("PORT", "9135"))
    app.run(host="0.0.0.0", port=port, debug=False, use_reloader=False)
