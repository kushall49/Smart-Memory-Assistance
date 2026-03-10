"""
Smart Memory Assistant — One-Click Launcher
=============================================
Run this file to start the full web application:
    python run.py

This script:
  1. Verifies .env is present (warns if missing)
  2. Checks MongoDB is reachable
  3. Launches the FastAPI server via uvicorn with hot-reload

Usage:
    python run.py            # default: port 8000
    python run.py --port 9000
"""

import os
import sys
import socket
import argparse
from pathlib import Path

# ── Ensure we're running from the project root ────────────────────────────────
ROOT = Path(__file__).parent
os.chdir(ROOT)

# ── Load .env early so we can read MONGODB_URI ────────────────────────────────
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    print("[WARN] python-dotenv not installed — run: pip install python-dotenv")


def check_env():
    """Warn if .env is missing or GROQ_API_KEY is not set."""
    env_file = ROOT / ".env"
    if not env_file.exists():
        print("─" * 60)
        print("[WARN] .env file not found!")
        print(f"  Copy .env.example → .env and fill in your values:")
        print(f"  cp .env.example .env")
        print("─" * 60)
    else:
        print("[OK] .env file found")

    groq_key = os.getenv("GROQ_API_KEY", "")
    if not groq_key or groq_key == "your_groq_api_key_here":
        print("[WARN] GROQ_API_KEY is not set — summarization will be unavailable")
    else:
        masked = groq_key[:6] + "…" + groq_key[-4:]
        print(f"[OK] GROQ_API_KEY found ({masked})")


def check_mongodb():
    """Try to TCP-connect to MongoDB to give an early warning if it is down."""
    mongo_uri = os.getenv("MONGODB_URI", "mongodb://127.0.0.1:27017/facedetect")

    # Extract host:port from URI (simple parse, not full spec)
    host, port = "127.0.0.1", 27017
    try:
        if mongo_uri.startswith("mongodb://"):
            parts = mongo_uri.replace("mongodb://", "").split("/")[0]
            if ":" in parts:
                host, port = parts.split(":", 1)
                port = int(port)
            elif parts:
                host = parts
    except Exception:
        pass

    if mongo_uri.startswith("mongodb+srv://"):
        print("[INFO] MongoDB Atlas URI detected — skipping TCP pre-check")
        return

    try:
        with socket.create_connection((host, port), timeout=3):
            print(f"[OK] MongoDB reachable at {host}:{port}")
    except (socket.timeout, ConnectionRefusedError, OSError):
        print(f"[WARN] MongoDB NOT reachable at {host}:{port}")
        print("  Make sure MongoDB is running:  mongod --dbpath <path>")
        print("  (The server will still start — face features may fail)")


def print_banner(host: str, port: int):
    """Print the startup banner with all useful URLs."""
    width = 60
    print()
    print("═" * width)
    print("  🧠  Smart Memory Assistant")
    print("═" * width)
    print(f"  Dashboard  →  http://localhost:{port}")
    print(f"  API Docs   →  http://localhost:{port}/docs")
    print(f"  OpenAPI    →  http://localhost:{port}/redoc")
    print(f"  Health     →  http://localhost:{port}/health")
    print("─" * width)
    print("  Models loading at startup — first request may take ~30 s")
    print("  Press  Ctrl+C  to stop")
    print("═" * width)
    print()


def main():
    parser = argparse.ArgumentParser(description="Start the Smart Memory Assistant server")
    parser.add_argument("--host", default="0.0.0.0",  help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", default=8000, type=int, help="Port (default: 8000)")
    parser.add_argument("--no-reload", action="store_true", help="Disable auto-reload")
    args = parser.parse_args()

    # ── Pre-flight checks ────────────────────────────────────────────────────
    print("\n[PRE-FLIGHT CHECKS]")
    check_env()
    check_mongodb()

    # ── Print startup banner ─────────────────────────────────────────────────
    print_banner(args.host, args.port)

    # ── Add faceDetect & audio_to_text to Python path ────────────────────────
    sys.path.insert(0, str(ROOT / "faceDetect"))
    sys.path.insert(0, str(ROOT / "audio_to_text"))

    # ── Launch uvicorn ───────────────────────────────────────────────────────
    try:
        import uvicorn
    except ImportError:
        print("[ERROR] uvicorn not installed. Run: pip install 'uvicorn[standard]'")
        sys.exit(1)

    uvicorn.run(
        "main_api:app",
        host=args.host,
        port=args.port,
        reload=not args.no_reload,
        reload_dirs=[str(ROOT)],
        log_level="info",
    )


if __name__ == "__main__":
    main()
