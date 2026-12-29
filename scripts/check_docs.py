#!/usr/bin/env python3
"""Validate issue markdown structure, exact tail, math balance, leak hygiene, and PYC_COUNT=0.

Refuses -O / PYTHONOPTIMIZE.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

if not __debug__:
    sys.stderr.write("ERROR: refusing to run under Python optimization (-O / PYTHONOPTIMIZE).\n")
    sys.exit(2)

EXPECTED_HEADERS = [
    "### Problem",
    "### Which open part does this address?",
    "### Earlier submissions this builds on",
    "### Result",
    "### Claim",
    "### Checker verdict",
    "### Materials",
    "### AI trajectory",
    "### Sources used",
    "### Tools used",
    "### AI models and settings",
    "### Harness",
    "### Approximate AI working time",
    "### Tokens or cost",
    "### Contributors",
    "### Notes",
    "### Confirmation",
    "### Credit consent",
]
EXPECTED_CONTRIB = "Xiao Huang | Duke University | https://orcid.org/0000-0002-8680-7029 | xiaohuang-6 | solver"
EXPECTED_TAIL = (
    "### Confirmation\n\n"
    "- [x] Every reference is real and was opened by me or my agent; no number, citation or quote is invented.\n"
    "- [x] I agree that the text of this issue is published under CC BY 4.0. OpenRSI Foundation may archive and redistribute the linked materials at the pinned version, under their own license if they carry one, otherwise text and data under CC BY 4.0 and code under Apache-2.0.\n\n"
    "### Credit consent\n\n"
    "- [x] I agree to be credited as an author on OpenRSI-Physics follow-up papers according to contribution (each listed contributor has agreed).\n"
    "- [x] The website may show contributors' names and affiliations.\n"
)

LEAK_PATTERNS = [
    re.compile("/" + "pscratch/"),
    re.compile("/" + "global/" + "homes/"),
    re.compile("/" + "global/" + "cfs/"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"gho_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"users\.noreply\.github\.com"),
    re.compile(r"(?<![A-Za-z0-9])nid00[0-9]{4}(?![A-Za-z0-9])"),
    re.compile(r"(?<![A-Za-z0-9])nid20[0-9]{4}(?![A-Za-z0-9])"),
    re.compile(r"(?<![A-Za-z0-9])login0[0-9](?![A-Za-z0-9])"),
    re.compile(r"(?<![0-9.])6[34][0-9]{6}(?![0-9.])"),
]


def check_math_balance(text: str, label: str) -> None:
    if re.search(r"^>\s*```math", text, re.M):
        raise ValueError(f"{label}: forbidden '> ```math' blockquote fence found")
    # Strip fenced code blocks and inline code spans
    cleaned = re.sub(r"```.*?```", "", text, flags=re.S)
    cleaned = re.sub(r"`[^`\n]+`", "", cleaned)
    cleaned = cleaned.replace(r"\$", "")
    dd_count = cleaned.count("$$")
    if dd_count % 2 != 0:
        raise ValueError(f"{label}: unbalanced $$ count = {dd_count}")
    no_dd = re.sub(r"\$\$.*?\$\$", "", cleaned, flags=re.S)
    s_count = no_dd.count("$")
    if s_count % 2 != 0:
        raise ValueError(f"{label}: unbalanced $ count = {s_count}")


def check_leaks_dir(repo_dir: Path) -> int:
    hits = 0
    for p in repo_dir.rglob("*"):
        if ".git" in p.parts:
            continue
        if not p.is_file():
            continue
        if p.name == "check_docs.py":
            continue
        if p.suffix in (".pdf", ".tex"):
            print(f"FORBIDDEN_FILE: {p}")
            hits += 1
            continue
        if p.suffix in (".json", ".jsonl", ".md", ".py", ".cpp", ".sh", ".txt", ""):
            txt = p.read_text(encoding="utf-8", errors="replace")
            for rx in LEAK_PATTERNS:
                if rx.search(txt):
                    print(f"LEAK_HIT {rx.pattern} in {p.relative_to(repo_dir)}")
                    hits += 1
    return hits


def main() -> None:
    args = sys.argv[1:]
    if not args:
        raise SystemExit("Usage: check_docs.py <issue.md> [doc.md ...] [--repo-dir <dir>]")
    repo_dir = None
    files = []
    i = 0
    while i < len(args):
        if args[i] == "--repo-dir":
            repo_dir = Path(args[i + 1])
            i += 2
        else:
            files.append(Path(args[i]))
            i += 1

    if files:
        issue_path = files[0]
        issue = issue_path.read_text(encoding="utf-8")
        lines = issue.splitlines()
        headers = [ln for ln in lines if ln.startswith("### ")]
        if headers != EXPECTED_HEADERS:
            raise ValueError(f"Header mismatch: expected {len(EXPECTED_HEADERS)}, got {len(headers)}: {headers}")
        nested = [ln for ln in lines if re.match(r"^#{4,}\s", ln)]
        if nested:
            raise ValueError(f"Nested headings (####+) found: {nested}")
        if re.search(r"^[ \t]+###\s", issue, re.M):
            raise ValueError("Indented/nested ### heading found")
        ci = lines.index("### Contributors")
        contrib_lines = [ln for ln in lines[ci + 1 : ci + 5] if ln.strip()]
        if not contrib_lines or contrib_lines[0] != EXPECTED_CONTRIB:
            raise ValueError(f"Contributors line mismatch: {contrib_lines!r}")
        if not issue.endswith(EXPECTED_TAIL):
            raise ValueError("Issue tail does not byte-match reference Confirmation + Credit consent tail")
        # Also verify exact leak scan on issue text
        for rx in LEAK_PATTERNS:
            if rx.search(issue):
                raise ValueError(f"Leak pattern in issue markdown: {rx.pattern}")
        check_math_balance(issue, str(issue_path))
        for dp in files[1:]:
            check_math_balance(dp.read_text(encoding="utf-8"), str(dp))

    pyc_count = 0
    leak_hits = 0
    if repo_dir is not None:
        pyc_count = sum(1 for p in repo_dir.rglob("*") if ".git" not in p.parts and (p.suffix == ".pyc" or p.name == "__pycache__"))
        if pyc_count != 0:
            raise ValueError(f"PYC_COUNT={pyc_count} (expected 0)")
        leak_hits = check_leaks_dir(repo_dir)
        if leak_hits != 0:
            raise ValueError(f"LEAK_HITS={leak_hits} (expected 0)")

    print(f"DOC_CHECKS_OK headers=18 math_files={len(files)} PYC_COUNT={pyc_count} LEAK_HITS={leak_hits}")


if __name__ == "__main__":
    main()
