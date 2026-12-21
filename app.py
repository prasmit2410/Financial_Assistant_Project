from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = PROJECT_DIR / "backend"

if __name__ == "__main__":
    venv_python = PROJECT_DIR / ".venv" / "Scripts" / "python.exe"
    if venv_python.is_file() and Path(sys.executable).resolve() != venv_python.resolve():
        raise SystemExit(
            subprocess.call(
                [
                    str(venv_python),
                    str(Path(__file__).resolve()),
                    *sys.argv[1:],
                ]
            )
        )

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from financial_assistant.web import create_app  # noqa: E402

app = create_app(serve_frontend=__name__ == "__main__")


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=int(os.getenv("PORT", "5000")),
        debug=app.config["DEBUG"],
    )
