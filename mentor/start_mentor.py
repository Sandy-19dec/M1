"""
Mentor — Unified Laptop & Mobile Automated Launcher.

Starts Mentor concurrently on:
  - HTTP  http://localhost:8000     (Laptop instant access)
  - HTTPS https://<LAN-IP>:8443     (Mobile Wi-Fi access with microphone support)

Also generates a local SAN TLS certificate automatically and prints a scannable
QR code in the terminal for one-tap mobile opening.
"""
from __future__ import annotations
import argparse
import asyncio
from pathlib import Path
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
from utils.tls import ensure_lan_tls_certs, get_lan_ip  # noqa: E402


async def _serve(http_port: int, https_port: int, open_browser: bool) -> None:
    lan_ip = get_lan_ip()
    certs = ensure_lan_tls_certs(BACKEND_DIR / ".certs", lan_ip=lan_ip)

    laptop_url = f"http://localhost:{http_port}"
    mobile_url = f"https://{lan_ip}:{https_port}" if certs else f"http://{lan_ip}:{http_port}"

    print("\n" + "=" * 62)
    print("  MENTOR — Bilingual Emotion-Aware Voice Companion")
    print("=" * 62)
    print(f"  Laptop URL : {laptop_url}")
    print(f"  Mobile URL : {mobile_url}")
    if certs:
        print("  Mobile TLS : Enabled (tap Advanced -> Proceed once on phone)")
    else:
        print("  Mobile TLS : OpenSSL not found (HTTP fallback active)")
    print("-" * 62)
    print("  Scan on mobile camera (same Wi-Fi):")
    try:
        print(render_qr_ascii(mobile_url))
    except Exception:
        pass
    print("=" * 62 + "\n")

    servers: list[uvicorn.Server] = []
    http_cfg = uvicorn.Config(app, host="0.0.0.0", port=http_port, log_level="warning")
    servers.append(uvicorn.Server(http_cfg))

    if certs:
        cert_path, key_path = certs
        https_cfg = uvicorn.Config(
            app,
            host="0.0.0.0",
            port=https_port,
            ssl_certfile=str(cert_path),
            ssl_keyfile=str(key_path),
            log_level="warning",
        )
        servers.append(uvicorn.Server(https_cfg))

    if open_browser:
        asyncio.get_running_loop().call_later(1.2, lambda: webbrowser.open(laptop_url))

    await asyncio.gather(*(srv.serve() for srv in servers))


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Mentor for Laptop & Mobile")
    parser.add_argument("--http-port", type=int, default=8000)
    parser.add_argument("--https-port", type=int, default=8443)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    try:
        asyncio.run(_serve(args.http_port, args.https_port, open_browser=not args.no_browser))
    except KeyboardInterrupt:
        print("\nMentor stopped.")


if __name__ == "__main__":
    main()
