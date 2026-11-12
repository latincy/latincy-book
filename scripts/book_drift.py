#!/usr/bin/env python3
"""Drift check for the LatinCy Book: what the book says vs. what is published.

Read-only. Compares the book source (notebook source cells, .qmd, requirements.txt)
against HuggingFace and the web, and reports findings by severity. Never edits files.

Checks
  wheels    every latincy wheel URL resolves (404 = CRITICAL) and is the latest (HIGH)
  spacy     every pinned/stated spaCy version is inside the current model card's range
  outputs   notebooks last committed before the model they load was last updated
  links     every other external URL in the source resolves
  watches   conditions registered in scripts/book_watches.toml (exit 0 = fired)
  slots     unfilled <<PJB>> slots (via ~/.claude/scripts/check-placeholders.sh)  # placeholder-ok

Usage
  uv run python scripts/book_drift.py [--json] [--no-links] [--only CHECK,...]

Exit: 2 = CRITICAL, 1 = HIGH, 0 = nothing above MEDIUM.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tomllib
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WATCHES = ROOT / "scripts" / "book_watches.toml"
PLACEHOLDERS = Path.home() / ".claude" / "scripts" / "check-placeholders.sh"
HF_ORG = "latincy"
UA = {"User-Agent": "latincy-book-drift/1.0"}
TIMEOUT = 15

SEVERITIES = ["CRITICAL", "HIGH", "MEDIUM", "INFO"]

WHEEL_RE = re.compile(
    r"https://huggingface\.co/latincy/(?P<repo>\w+)/resolve/main/"
    r"(?P<file>(?P=repo)-(?P<ver>[\w.]+)-py3-none-any\.whl)"
)
URL_RE = re.compile(r"https?://[^\s\"'<>)\]\\`]+")
SPACY_PIN_RE = re.compile(r"spacy\s*(?:==|>=|~=)\s*(\d+\.\d+\.\d+)", re.I)
SPACY_PROSE_RE = re.compile(r"spaCy\b[^.\n]{0,120}?\bv?(\d+\.\d+\.\d+)")
CARD_VERSION_RE = re.compile(r"\|\s*\*\*Version\*\*\s*\|\s*`([^`]+)`")
CARD_SPACY_RE = re.compile(r"\|\s*\*\*spaCy\*\*\s*\|\s*`([^`]+)`")
LOAD_RE = re.compile(r"spacy\.load\(\s*['\"](\w+)['\"]")


@dataclass
class Finding:
    severity: str
    check: str
    where: str
    kind: str  # mechanical | prose | output | external
    detail: str


@dataclass
class Chunk:
    where: str
    kind: str  # code | markdown | qmd | requirements
    text: str


# -- source --------------------------------------------------------------------


def chunks() -> list[Chunk]:
    """Source text the reader sees, cell by cell. Outputs are deliberately excluded."""
    out: list[Chunk] = []
    for nb in sorted(ROOT.glob("*.ipynb")):
        cells = json.loads(nb.read_text())["cells"]
        for i, cell in enumerate(cells):
            src = cell["source"]
            text = "".join(src) if isinstance(src, list) else src
            kind = "code" if cell["cell_type"] == "code" else "markdown"
            out.append(Chunk(f"{nb.name} cell {i}", kind, text))
    for qmd in sorted(ROOT.glob("*.qmd")):
        for n, line in enumerate(qmd.read_text().splitlines(), 1):
            out.append(Chunk(f"{qmd.name}:{n}", "qmd", line))
    req = ROOT / "requirements.txt"
    if req.exists():
        for n, line in enumerate(req.read_text().splitlines(), 1):
            out.append(Chunk(f"requirements.txt:{n}", "requirements", line))
    return out


def edit_kind(chunk: Chunk) -> str:
    return "prose" if chunk.kind in ("markdown", "qmd") else "mechanical"


# -- helpers -------------------------------------------------------------------


def vtuple(v: str) -> tuple[int, ...]:
    return tuple(int(p) for p in re.findall(r"\d+", v))


def in_range(version: str, spec: str) -> bool:
    ops = {">=": lambda a, b: a >= b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b,
           "<": lambda a, b: a < b, "==": lambda a, b: a == b}
    for clause in spec.split(","):
        m = re.match(r"\s*(>=|<=|==|>|<)\s*([\d.]+)", clause)
        if m and not ops[m[1]](vtuple(version), vtuple(m[2])):
            return False
    return True


def get(url: str, method: str = "GET") -> tuple[int, bytes]:
    req = urllib.request.Request(url, method=method, headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            return r.status, (r.read() if method == "GET" else b"")
    except urllib.error.HTTPError as e:
        return e.code, b""
    except (urllib.error.URLError, TimeoutError, OSError):
        return 0, b""


def status(url: str) -> int:
    code, _ = get(url, "HEAD")
    if code in (0, 403, 405, 429):  # some hosts refuse HEAD
        code, _ = get(url)
    return code


def hf_model(repo: str) -> dict | None:
    code, body = get(f"https://huggingface.co/api/models/{HF_ORG}/{repo}")
    if code != 200:
        return None
    info = json.loads(body)
    wheels = [s["rfilename"] for s in info.get("siblings", []) if s["rfilename"].endswith(".whl")]
    versions = sorted({m[1] for w in wheels if (m := re.match(rf"{repo}-([\w.]+)-py3", w))},
                      key=vtuple)
    _, card = get(f"https://huggingface.co/{HF_ORG}/{repo}/raw/main/README.md")
    card_text = card.decode("utf-8", "replace")
    spacy = CARD_SPACY_RE.search(card_text)
    return {
        "latest": versions[-1] if versions else None,
        "versions": versions,
        "spacy": spacy[1] if spacy else None,
        "last_modified": info.get("lastModified"),
    }


def git_date(path: str) -> datetime | None:
    out = subprocess.run(["git", "log", "-1", "--format=%cI", "--", path],
                         cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return datetime.fromisoformat(out) if out else None


# -- checks --------------------------------------------------------------------


def check_wheels(src: list[Chunk], models: dict) -> list[Finding]:
    found = []
    refs = [(c, m) for c in src for m in WHEEL_RE.finditer(c.text)]
    codes = dict(zip({m[0] for _, m in refs},
                     ThreadPoolExecutor(8).map(status, {m[0] for _, m in refs})))
    for c, m in refs:
        info = models.get(m["repo"]) or {}
        latest = info.get("latest")
        if codes[m[0]] == 404:
            fix = f"; latest is {latest}" if latest else ""
            found.append(Finding("CRITICAL", "wheels", c.where, "mechanical",
                                 f"{m['file']} is 404 on HuggingFace{fix}"))
        elif m["ver"] != "any" and latest and vtuple(m["ver"]) < vtuple(latest):
            found.append(Finding("HIGH", "wheels", c.where, "mechanical",
                                 f"{m['repo']} pinned to {m['ver']}; latest is {latest}"))
    return found


def check_spacy(src: list[Chunk], models: dict) -> list[Finding]:
    spec = next((models[r]["spacy"] for r in ("la_core_web_lg", "la_core_web_sm")
                 if models.get(r, {}).get("spacy")), None)
    if not spec:
        return [Finding("MEDIUM", "spacy", "HF model cards", "external",
                        "could not read a spaCy range from la_core_web_lg/sm model cards")]
    found = []
    for c in src:
        regex = SPACY_PIN_RE if c.kind in ("code", "requirements") else SPACY_PROSE_RE
        for m in regex.finditer(c.text):
            if not in_range(m[1], spec):
                found.append(Finding("HIGH", "spacy", c.where, edit_kind(c),
                                     f"states spaCy {m[1]}; current models require {spec}"))
    return found


def check_outputs(models: dict) -> list[Finding]:
    found = []
    for nb in sorted(ROOT.glob("*.ipynb")):
        cells = json.loads(nb.read_text())["cells"]
        loaded = {m for c in cells if c["cell_type"] == "code"
                  for m in LOAD_RE.findall("".join(c["source"]))}
        has_output = any(c.get("outputs") for c in cells if c["cell_type"] == "code")
        committed = git_date(nb.name)
        if not (loaded and has_output and committed):
            continue
        newer = []
        for repo in sorted(loaded):
            lm = (models.get(repo) or {}).get("last_modified")
            if lm and datetime.fromisoformat(lm.replace("Z", "+00:00")) > committed:
                newer.append(f"{repo} ({models[repo]['latest']}, {lm[:10]})")
        if newer:
            found.append(Finding("MEDIUM", "outputs", nb.name, "output",
                                 f"outputs committed {committed.date()}; updated since: "
                                 + ", ".join(newer)))
    return found


def check_links(src: list[Chunk]) -> list[Finding]:
    urls: dict[str, list[str]] = {}
    for c in src:
        for u in URL_RE.findall(c.text):
            u = u.rstrip(".,;:")
            if WHEEL_RE.match(u) or "localhost" in u:
                continue
            urls.setdefault(u, []).append(c.where)
    codes = dict(zip(urls, ThreadPoolExecutor(8).map(status, urls)))
    found = []
    for u, code in sorted(codes.items()):
        if code == 404 or code == 410:
            sev, what = "HIGH", f"{code}"
        elif code == 0 or code >= 400:
            sev, what = "MEDIUM", "unreachable" if code == 0 else f"{code}"
        else:
            continue
        found.append(Finding(sev, "links", ", ".join(urls[u][:3]), "external", f"{what}: {u}"))
    return found


def check_watches() -> list[Finding]:
    if not WATCHES.exists():
        return []
    found = []
    for w in tomllib.loads(WATCHES.read_text()).get("watch", []):
        r = subprocess.run(w["check"], shell=True, cwd=ROOT, capture_output=True)
        if r.returncode == 0:
            found.append(Finding("HIGH", "watches", w["revisit"], w.get("kind", "mechanical"),
                                 f"[{w['id']}] fired: {w['when']}"))
        elif r.returncode != 1:
            found.append(Finding("INFO", "watches", w["revisit"], "external",
                                 f"[{w['id']}] could not be evaluated here (exit {r.returncode})"))
    return found


def check_slots() -> list[Finding]:
    if not PLACEHOLDERS.exists():
        return []
    r = subprocess.run([str(PLACEHOLDERS), str(ROOT)], capture_output=True, text=True)
    sev = {2: "CRITICAL", 1: "HIGH"}.get(r.returncode)
    if not sev:
        return []
    return [Finding(sev, "slots", line.split(":", 2)[0], "prose", line.strip())
            for line in r.stdout.splitlines() if line.strip()]


# -- report --------------------------------------------------------------------


def report(findings: list[Finding], models: dict) -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [f"# LatinCy Book drift report — {now}", "", "## Published (HuggingFace)", "",
             "| repo | latest | spaCy | updated |", "|---|---|---|---|"]
    for repo, info in sorted(models.items()):
        if info:
            lines.append(f"| {repo} | {info['latest']} | {info['spacy'] or '—'} "
                         f"| {(info['last_modified'] or '')[:10]} |")
    for sev in SEVERITIES:
        hits = [f for f in findings if f.severity == sev]
        if hits:
            lines += ["", f"## {sev} ({len(hits)})", "",
                      "| check | where | edit | detail |", "|---|---|---|---|"]
            lines += [f"| {f.check} | {f.where} | {f.kind} | {f.detail} |" for f in hits]
    if not findings:
        lines += ["", "No drift found."]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--no-links", action="store_true")
    ap.add_argument("--only", help="comma-separated: wheels,spacy,outputs,links,watches,slots")
    args = ap.parse_args()
    only = set(args.only.split(",")) if args.only else None
    run = lambda name: (only is None or name in only) and not (name == "links" and args.no_links)

    src = chunks()
    repos = {m["repo"] for c in src for m in WHEEL_RE.finditer(c.text)}
    repos |= {r for c in src if c.kind == "code" for r in LOAD_RE.findall(c.text)}
    repos = {r for r in repos if r.startswith("la_")}
    models = dict(zip(sorted(repos), ThreadPoolExecutor(8).map(hf_model, sorted(repos))))

    findings: list[Finding] = []
    if run("wheels"):
        findings += check_wheels(src, models)
    if run("spacy"):
        findings += check_spacy(src, models)
    if run("outputs"):
        findings += check_outputs(models)
    if run("links"):
        findings += check_links(src)
    if run("watches"):
        findings += check_watches()
    if run("slots"):
        findings += check_slots()
    findings.sort(key=lambda f: SEVERITIES.index(f.severity))

    if args.json:
        print(json.dumps({"models": models, "findings": [asdict(f) for f in findings]}, indent=2))
    else:
        print(report(findings, models))
    sevs = {f.severity for f in findings}
    return 2 if "CRITICAL" in sevs else 1 if "HIGH" in sevs else 0


if __name__ == "__main__":
    sys.exit(main())
