"""Run the repository reproducibility checks for the TV1 handoff.

This check is intentionally non-destructive: it validates the existing
processed artifacts and runs the semantic/leakage QA. Full raw-data rebuild is
documented separately because it is a multi-minute operation and overwrites
generated Parquet files.

Usage:
    python scripts/repro_check.py
    python scripts/repro_check.py --require-downstream
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


# The QA script imports ``src``. Make direct script execution independent of
# the caller's PYTHONPATH while preserving the repository-root working dir.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def run_command(root: Path, command: list[str]) -> dict[str, Any]:
    completed = subprocess.run(
        command,
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    output = (completed.stdout + "\n" + completed.stderr).strip()
    return {
        "command": " ".join(command),
        "returncode": completed.returncode,
        "ok": completed.returncode == 0,
        "output_tail": output[-4000:],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--require-downstream", action="store_true")
    parser.add_argument(
        "--json",
        type=Path,
        default=Path("report/task1_Hanh/repro_check.json"),
    )
    args = parser.parse_args()
    root = args.root.resolve()

    required_files = [
        root / "requirements.txt",
        root / "docs" / "DATA_CONTRACT.md",
        root / "scripts" / "normalize_raw.py",
        root / "scripts" / "build_step1_3.py",
        root / "scripts" / "verify_schema.py",
        root / "scripts" / "verify_step1_3.py",
        root / "scripts" / "qa_downstream.py",
    ]
    missing = [str(path) for path in required_files if not path.is_file()]
    checks: list[dict[str, Any]] = []
    checks.append(
        {
            "command": "required repository files",
            "returncode": 0 if not missing else 1,
            "ok": not missing,
            "missing": missing,
        }
    )

    python = sys.executable
    checks.append(
        run_command(root, [python, "scripts/verify_schema.py", "--stage", "processed"])
    )
    checks.append(
        run_command(
            root,
            [
                python,
                "scripts/verify_step1_3.py",
                "--data-dir",
                "data/processed",
                "--normalized",
                "data/processed/events_normalized.parquet",
            ],
        )
    )
    qa_command = [python, "scripts/qa_downstream.py"]
    if args.require_downstream:
        qa_command.append("--require-downstream")
    checks.append(run_command(root, qa_command))
    checks.append(run_command(root, [python, "-m", "compileall", "-q", "scripts", "src"]))
    checks.append(run_command(root, [python, "-m", "pip", "check"]))

    result = {
        "ok": all(check["ok"] for check in checks),
        "mode": "strict_downstream" if args.require_downstream else "processed_stage",
        "checks": checks,
        "note": (
            "This check is non-destructive. To rebuild from raw, run normalize_raw.py "
            "then build_step1_3.py with --overwrite before repeating this check."
        ),
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
