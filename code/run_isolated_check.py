"""Optional: run the full pipeline and verification while refusing any file access outside this repository
(except the Python installation and operating-system files) and any network access.

    python code/run_isolated_check.py
"""
from __future__ import annotations

import os, runpy, site, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ALLOWED = [str(REPO)] + [p for p in {sys.prefix, sys.base_prefix, sys.exec_prefix, *site.getsitepackages(), site.getusersitepackages()} if p] + \
          ["/dev/", "/System/", "/usr/", "/etc/", "/private/etc/", "/private/var/folders", "/var/folders", "/tmp", "/private/tmp", os.path.expanduser("~/.matplotlib"),
           os.path.expanduser("~/.cache/matplotlib"), "/Library/Fonts", "/System/Library/Fonts", os.path.expanduser("~/Library/Fonts")]
BLOCKED = []


def audit(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        p = os.path.abspath(os.fsdecode(args[0]))
        if not any(p.startswith(a) for a in ALLOWED):
            BLOCKED.append(p); raise PermissionError(f"isolation: {p}")
    if event in ("socket.connect", "socket.getaddrinfo", "urllib.Request"):
        raise PermissionError("isolation: network access")


if __name__ == "__main__":
    sys.addaudithook(audit)
    sys.path.insert(0, str(REPO / "code"))
    runpy.run_path(str(REPO / "code" / "run_all.py"), run_name="__main__")
    try:
        runpy.run_path(str(REPO / "code" / "verify_against_reference.py"), run_name="__main__")
    except SystemExit as e:
        code = e.code
    else:
        code = 0
    print(f"blocked file accesses outside repository: {len(BLOCKED)}")
    sys.exit(code)
