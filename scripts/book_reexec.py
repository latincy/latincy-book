#!/usr/bin/env python3
"""Re-execute book notebooks into scratch/ and diff their outputs against the committed ones.

Run inside an environment that has spaCy, the LatinCy models, nbclient and ipykernel
(see the book-living skill). Committed notebooks are never touched; executed copies go
to --out. For each code cell whose text output changed, the report names the nearest
markdown cells before and after it — the prose that may describe that output.

Usage
  python scripts/book_reexec.py [NOTEBOOK ...] [--out scratch/reexec] [--diff-only]

Exit: 1 if any output changed or a notebook failed to execute, else 0.
"""

from __future__ import annotations

import argparse
import difflib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def text_outputs(cell: dict) -> str:
    """Comparable text of a cell's outputs; execution counts and images are ignored."""
    parts = []
    for o in cell.get("outputs", []):
        if o["output_type"] == "stream":
            parts.append("".join(o["text"]))
        elif o["output_type"] in ("execute_result", "display_data"):
            data = o.get("data", {})
            if "text/plain" in data:
                parts.append("".join(data["text/plain"]))
            elif "text/html" in data:
                parts.append("[html output]")
        elif o["output_type"] == "error":
            parts.append(f"ERROR {o['ename']}: {o['evalue']}")
    return "".join(parts)


def neighbour(cells: list[dict], i: int, step: int) -> int | None:
    j = i + step
    while 0 <= j < len(cells):
        if cells[j]["cell_type"] == "markdown":
            return j
        j += step
    return None


def execute(src: Path, dest: Path) -> str | None:
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError

    nb = nbformat.read(src, as_version=4)
    client = NotebookClient(nb, timeout=900, kernel_name="python3",
                            resources={"metadata": {"path": str(ROOT)}})
    error = None
    try:
        client.execute()
    except CellExecutionError as e:
        error = str(e).splitlines()[0] if str(e) else "CellExecutionError"
    nb.metadata.kernelspec = json.loads(src.read_text())["metadata"].get("kernelspec", {})
    nbformat.write(nb, dest)
    return error


def diff(old_path: Path, new_path: Path) -> list[str]:
    old = json.loads(old_path.read_text())["cells"]
    new = json.loads(new_path.read_text())["cells"]
    lines = []
    for i, (a, b) in enumerate(zip(old, new)):
        if a["cell_type"] != "code":
            continue
        before, after = text_outputs(a), text_outputs(b)
        if before == after:
            continue
        prose = [str(j) for j in (neighbour(old, i, -1), neighbour(old, i, 1)) if j is not None]
        lines.append(f"### {old_path.name} cell {i}  (prose to check: cells {', '.join(prose)})")
        lines.append("```diff")
        lines += list(difflib.unified_diff(before.splitlines(), after.splitlines(),
                                           "committed", "re-executed", lineterm="", n=1))[2:]
        lines.append("```")
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("notebooks", nargs="*", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "scratch" / "reexec")
    ap.add_argument("--diff-only", action="store_true", help="diff existing copies in --out")
    args = ap.parse_args()

    notebooks = [ROOT / n.name for n in args.notebooks] or sorted(ROOT.glob("*.ipynb"))
    args.out.mkdir(parents=True, exist_ok=True)
    report, changed = ["# Re-execution diff", ""], 0
    for nb in notebooks:
        dest = args.out / nb.name
        if not args.diff_only:
            print(f"executing {nb.name} …", file=sys.stderr)
            if err := execute(nb, dest):
                report += [f"### {nb.name}: FAILED — {err}", ""]
                changed += 1
                continue
        if not dest.exists():
            report += [f"### {nb.name}: no executed copy in {args.out}", ""]
            continue
        hunks = diff(nb, dest)
        changed += bool(hunks)
        report += hunks or [f"{nb.name}: outputs unchanged"]
        report.append("")
    print("\n".join(report))
    return 1 if changed else 0


if __name__ == "__main__":
    sys.exit(main())
