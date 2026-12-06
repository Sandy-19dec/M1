"""
Mentor — Free Instant Public HTTPS Launcher (Use Anywhere on Mobile & Laptop).

Starts Mentor locally on port 8000 and opens a zero-signup free HTTPS reverse
tunnel via Windows built-in OpenSSH (`localhost.run`), printing a public
`https://....lhr.life` URL + scannable QR code that works on 4G/5G mobile data
and any laptop browser.
"""
from __future__ import annotations
import asyncio
from pathlib import Path
import re
import shutil
import subprocess
import sys
import webbrowser

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import uvicorn

ROOT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from main import app  # noqa: E402
from utils.qr import render_qr_ascii  # noqa: E402

_PUBLIC_URL_RE = re.compile(r"https://[a-zA-Z0-9.-]+\.(?:lhr\.life|localhost\.run)")


async def _tunnel_watcher(port: int, open_browser: bool) -> None:
    ssh_exe = shutil.which("ssh") or r"C:\Windows\System32\OpenSSH\ssh.exe"
    if not Path(ssh_exe).is_file():
        print("OpenSSH client not found. Falling back to local mode: http://localhost:8000")
        return

    await asyncio.sleep(1.5)
    print(f"Opening free public HTTPS tunnel to http://localhost:{port} ...")
    proc = await asyncio.create_subprocess_exec(
        ssh_exe,
        "-o", "StrictHostKeyChecking=no",
        "-o", "ServerAliveInterval=30",
        "-R", f"80:localhost:{port}",
        "nokey@localhost.run",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )

    printed_url = False
    assert proc.stdout is not None
    while True:
        raw_line = await proc.stdout.readline()
        if not raw_line:
            break
        line = raw_line.decode("utf-8", errors="replace").strip()
        match = _PUBLIC_URL_RE.search(line)
        if match and not printed_url:
            printed_url = True
            public_url = match.group(0)
            print("\n" + "=" * 64)
            print("  MENTOR IS LIVE PUBLICLY (FREE HTTPS — USE ANYWHERE)")
            print("=" * 64)
            print(f"  Public URL (Laptop & Mobile): {public_url}")
            print(f"  Local URL                   : http://localhost:{port}")
            print("-" * 64)
            print("  Scan on mobile camera (works on 4G/5G or Wi-Fi):")
            try:
                print(render_qr_ascii(public_url))
            except Exception:
                pass
            print("=" * 64 + "\n")
            if open_browser:
                webbrowser.open(public_url)


async def _run(port: int, open_browser: bool) -> None:
    cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(cfg)
    await asyncio.gather(
        server.serve(),
        _tunnel_watcher(port, open_browser),
    )


if __name__ == "__main__":
    try:
        asyncio.run(_run(port=8000, open_browser="--no-browser" not in sys.argv))
    except KeyboardInterrupt:
        print("\nMentor public session stopped.")
