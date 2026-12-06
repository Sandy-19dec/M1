"""
Mentor — Local LAN IP Discovery & Automatic Self-Signed HTTPS Certificate Utility.

Generates a valid SAN TLS certificate (localhost, 127.0.0.1, and current LAN IP)
using:
  1. `openssl` (PATH or Git for Windows), OR
  2. Built-in Windows PowerShell .NET `CertificateRequest` + pure-Python PKCS#1 DER
     (zero external dependencies required — works on any Windows 10/11 laptop).
"""
from __future__ import annotations
import base64
import json
from pathlib import Path
import shutil
import socket
import subprocess


def get_lan_ip() -> str:
    """Detect the active local Wi-Fi/Ethernet IPv4 address."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except Exception:
        pass
    try:
        hostname_ips = socket.gethostbyname_ex(socket.gethostname())[2]
        for ip in hostname_ips:
            if not ip.startswith("127.") and ":" not in ip:
                return ip
    except Exception:
        pass
    return "127.0.0.1"


def find_openssl() -> str | None:
    """Locate openssl executable in PATH or Git for Windows."""
    direct = shutil.which("openssl")
    if direct:
        return direct
    git_exe = shutil.which("git")
    if git_exe:
        git_root = Path(git_exe).resolve().parent.parent
        for rel in [
            Path("usr/bin/openssl.exe"),
            Path("ucrt64/bin/openssl.exe"),
            Path("mingw64/bin/openssl.exe"),
        ]:
            cand = git_root / rel
            if cand.is_file():
                return str(cand)
    for fallback in [
        r"C:\Program Files\Git\usr\bin\openssl.exe",
        r"D:\Program Files\Git\usr\bin\openssl.exe",
        r"C:\Program Files\OpenSSL-Win64\bin\openssl.exe",
    ]:
        if Path(fallback).is_file():
            return fallback
    return None


def _der_len(length: int) -> bytes:
    if length < 0x80:
        return bytes([length])
    raw = length.to_bytes((length.bit_length() + 7) // 8, "big")
    return bytes([0x80 | len(raw)]) + raw


def _der_int(unsigned_be: bytes) -> bytes:
    trimmed = unsigned_be.lstrip(b"\x00") or b"\x00"
    if trimmed[0] & 0x80:
        trimmed = b"\x00" + trimmed
    return b"\x02" + _der_len(len(trimmed)) + trimmed


def _der_seq(items: list[bytes]) -> bytes:
    body = b"".join(items)
    return b"\x30" + _der_len(len(body)) + body


def _to_pem(label: str, der_bytes: bytes) -> str:
    b64 = base64.b64encode(der_bytes).decode("ascii")
    lines = [b64[i : i + 64] for i in range(0, len(b64), 64)]
    return f"-----BEGIN {label}-----\n" + "\n".join(lines) + f"\n-----END {label}-----\n"


def _generate_via_windows_dotnet(cert_path: Path, key_path: Path, ip: str) -> bool:
    """Generate SAN X.509 cert + PKCS#1 RSA key using built-in Windows .NET Framework."""
    ip_line = f'$san.AddIpAddress([System.Net.IPAddress]::Parse("{ip}"))\n' if ip and ip != "127.0.0.1" else ""
    ps_script = (
        '$ErrorActionPreference = "Stop"\n'
        '$rsa = [System.Security.Cryptography.RSA]::Create(2048)\n'
        '$req = [System.Security.Cryptography.X509Certificates.CertificateRequest]::new('
        '"CN=Mentor Local Voice Agent", $rsa, '
        '[System.Security.Cryptography.HashAlgorithmName]::SHA256, '
        '[System.Security.Cryptography.RSASignaturePadding]::Pkcs1)\n'
        '$san = [System.Security.Cryptography.X509Certificates.SubjectAlternativeNameBuilder]::new()\n'
        '$san.AddDnsName("localhost")\n'
        '$san.AddIpAddress([System.Net.IPAddress]::Parse("127.0.0.1"))\n'
        + ip_line +
        '$req.CertificateExtensions.Add($san.Build())\n'
        '$now = [DateTimeOffset]::UtcNow\n'
        '$cert = $req.CreateSelfSigned($now.AddDays(-1), $now.AddDays(365))\n'
        '$p = $rsa.ExportParameters($true)\n'
        '$out = @{\n'
        '  cert = [Convert]::ToBase64String($cert.Export([System.Security.Cryptography.X509Certificates.X509ContentType]::Cert))\n'
        '  n = [Convert]::ToBase64String($p.Modulus)\n'
        '  e = [Convert]::ToBase64String($p.Exponent)\n'
        '  d = [Convert]::ToBase64String($p.D)\n'
        '  p = [Convert]::ToBase64String($p.P)\n'
        '  q = [Convert]::ToBase64String($p.Q)\n'
        '  dp = [Convert]::ToBase64String($p.DP)\n'
        '  dq = [Convert]::ToBase64String($p.DQ)\n'
        '  qi = [Convert]::ToBase64String($p.InverseQ)\n'
        '}\n'
        'ConvertTo-Json $out -Compress\n'
    )
    encoded = base64.b64encode(ps_script.encode("utf-16le")).decode("ascii")
    res = subprocess.run(
        ["powershell", "-NoProfile", "-EncodedCommand", encoded],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if res.returncode != 0 or not res.stdout.strip():
        return False

    data = json.loads(res.stdout.strip())
    cert_der = base64.b64decode(data["cert"])
    pkcs1_der = _der_seq([
        _der_int(b"\x00"),
        _der_int(base64.b64decode(data["n"])),
        _der_int(base64.b64decode(data["e"])),
        _der_int(base64.b64decode(data["d"])),
        _der_int(base64.b64decode(data["p"])),
        _der_int(base64.b64decode(data["q"])),
        _der_int(base64.b64decode(data["dp"])),
        _der_int(base64.b64decode(data["dq"])),
        _der_int(base64.b64decode(data["qi"])),
    ])
    cert_path.write_text(_to_pem("CERTIFICATE", cert_der), encoding="utf-8")
    key_path.write_text(_to_pem("RSA PRIVATE KEY", pkcs1_der), encoding="utf-8")
    return True


def ensure_lan_tls_certs(cert_dir: Path, lan_ip: str | None = None) -> tuple[Path, Path] | None:
    """Create or reuse a SAN TLS certificate valid for localhost, 127.0.0.1, and LAN IP."""
    ip = lan_ip or get_lan_ip()
    cert_dir.mkdir(parents=True, exist_ok=True)
    cert_path = cert_dir / "mentor-cert.pem"
    key_path = cert_dir / "mentor-key.pem"
    marker_path = cert_dir / "lan_ip.txt"

    if cert_path.is_file() and key_path.is_file() and marker_path.is_file():
        if marker_path.read_text(encoding="utf-8").strip() == ip:
            return cert_path, key_path

    openssl = find_openssl()
    if openssl:
        san_entries = ["DNS:localhost", "IP:127.0.0.1"]
        if ip and ip != "127.0.0.1":
            san_entries.append(f"IP:{ip}")
        conf_path = cert_dir / "openssl-san.cnf"
        conf_path.write_text(
            "[req]\ndistinguished_name = req_distinguished_name\nx509_extensions = v3_req\nprompt = no\n\n"
            "[req_distinguished_name]\nCN = Mentor Local Voice Agent\n\n"
            f"[v3_req]\nkeyUsage = critical, digitalSignature, keyEncipherment\nextendedKeyUsage = serverAuth\nsubjectAltName = {', '.join(san_entries)}\n",
            encoding="utf-8",
        )
        res = subprocess.run(
            [
                openssl, "req", "-x509", "-nodes", "-days", "365",
                "-newkey", "rsa:2048", "-keyout", str(key_path),
                "-out", str(cert_path), "-config", str(conf_path),
            ],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and cert_path.is_file() and key_path.is_file():
            marker_path.write_text(ip, encoding="utf-8")
            return cert_path, key_path

    try:
        if _generate_via_windows_dotnet(cert_path, key_path, ip):
            marker_path.write_text(ip, encoding="utf-8")
            return cert_path, key_path
    except Exception:
        pass
    return None
