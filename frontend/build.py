from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

FRONTEND_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = FRONTEND_DIR / "dist"
API_BASE_URL = os.getenv("API_BASE_URL", "").strip().rstrip("/")

if not API_BASE_URL:
    raise SystemExit("Set API_BASE_URL to the deployed backend URL before building.")

if OUTPUT_DIR.exists():
    shutil.rmtree(OUTPUT_DIR)
OUTPUT_DIR.mkdir(parents=True)
shutil.copy2(FRONTEND_DIR / "index.html", OUTPUT_DIR / "index.html")
shutil.copytree(FRONTEND_DIR / "static", OUTPUT_DIR / "static")
(OUTPUT_DIR / "config.js").write_text(
    "window.FINANCIAL_API_BASE_URL = "
    f"{json.dumps(API_BASE_URL)};\n",
    encoding="utf-8",
)

print(f"Built static frontend in {OUTPUT_DIR}.")
