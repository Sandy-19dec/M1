"""
Mentor — Minimal Pure-Python QR Code Generator (SVG & Terminal ASCII).

Zero external dependencies. Encodes short URLs (up to ~53 bytes at Version 3-L
or ~78 bytes at Version 4-L) into standard ISO/IEC 18004 QR matrices so users
can scan the Mobile Connect QR code directly with their phone camera.
"""
from __future__ import annotations

# GF(256) with primitive polynomial 0x11D
_EXP = [0] * 512
_LOG = [0] * 256
_x = 1
for _i in range(255):
    _EXP[_i] = _x
    _EXP[_i + 255] = _x
    _LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D


def _gf_mul(a: int, b: int) -> int:
    return 0 if a == 0 or b == 0 else _EXP[_LOG[a] + _LOG[b]]


def _rs_generator(degree: int) -> list[int]:
    poly = [1]
    for i in range(degree):
        nxt = [0] * (len(poly) + 1)
        root = _EXP[i]
        for j, c in enumerate(poly):
            nxt[j] ^= c
            nxt[j + 1] ^= _gf_mul(c, root)
        poly = nxt
    return poly


def _rs_encode(data: list[int], ecc_len: int) -> list[int]:
    gen = _rs_generator(ecc_len)
    res = list(data) + [0] * ecc_len
    for i in range(len(data)):
        coef = res[i]
        if coef != 0:
            for j in range(len(gen)):
                res[i + j] ^= _gf_mul(gen[j], coef)
    return res[len(data):]


# Version specs for Error Correction Level L: (version, size, total_data_bytes, ecc_bytes, align_pos)
_VERSION_SPECS_L = [
    (1, 21, 19, 7, []),
    (2, 25, 34, 10, [18]),
    (3, 29, 55, 15, [22]),
    (4, 33, 80, 20, [26]),
    (5, 37, 108, 26, [30]),
]

# Precomputed 15-bit format strings for EC Level L (01) and masks 0..7
_FORMAT_STRINGS_L = [
    0x77C4, 0x72F3, 0x7DAA, 0x789D, 0x662F, 0x6318, 0x6C41, 0x6976
]


def generate_qr_matrix(text: str) -> list[list[bool]]:
    raw_bytes = text.encode("utf-8")
    spec = None
    for cand in _VERSION_SPECS_L:
        if len(raw_bytes) + 2 <= cand[2]:
            spec = cand
            break
    if spec is None:
        raise ValueError("Text too long for compact QR encoder")

    _, size, data_cap, ecc_len, align_positions = spec

    # Build bit stream: Byte mode (0100) + 8-bit length + bytes + terminator
    bits: list[int] = [0, 1, 0, 0]
    for b in range(7, -1, -1):
        bits.append((len(raw_bytes) >> b) & 1)
    for byte in raw_bytes:
        for b in range(7, -1, -1):
            bits.append((byte >> b) & 1)
    for _ in range(min(4, data_cap * 8 - len(bits))):
        bits.append(0)
    while len(bits) % 8 != 0:
        bits.append(0)

    codewords = [
        sum(bits[i + j] << (7 - j) for j in range(8))
        for i in range(0, len(bits), 8)
    ]
    pad_bytes = [0xEC, 0x11]
    idx = 0
    while len(codewords) < data_cap:
        codewords.append(pad_bytes[idx % 2])
        idx += 1

    ecc = _rs_encode(codewords, ecc_len)
    all_bits: list[int] = []
    for cw in codewords + ecc:
        for b in range(7, -1, -1):
            all_bits.append((cw >> b) & 1)

    matrix = [[False] * size for _ in range(size)]
    reserved = [[False] * size for _ in range(size)]

    def _set_func(r: int, c: int, val: bool) -> None:
        if 0 <= r < size and 0 <= c < size:
            matrix[r][c] = val
            reserved[r][c] = True

    def _place_finder(r0: int, c0: int) -> None:
        for dr in range(-1, 8):
            for dc in range(-1, 8):
                r, c = r0 + dr, c0 + dc
                if not (0 <= r < size and 0 <= c < size):
                    continue
                if dr in (-1, 7) or dc in (-1, 7):
                    _set_func(r, c, False)
                elif dr in (0, 6) or dc in (0, 6) or (2 <= dr <= 4 and 2 <= dc <= 4):
                    _set_func(r, c, True)
                else:
                    _set_func(r, c, False)

    _place_finder(0, 0)
    _place_finder(0, size - 7)
    _place_finder(size - 7, 0)

    # Alignment pattern
    for pos in align_positions:
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                val = abs(dr) == 2 or abs(dc) == 2 or (dr == 0 and dc == 0)
                _set_func(pos + dr, pos + dc, val)

    # Timing patterns
    for i in range(8, size - 8):
        _set_func(6, i, i % 2 == 0)
        _set_func(i, 6, i % 2 == 0)

    # Dark module + reserve format areas
    _set_func(size - 8, 8, True)
    for i in range(9):
        if i != 6:
            reserved[8][i] = True
            reserved[i][8] = True
    for i in range(8):
        reserved[8][size - 1 - i] = True
        reserved[size - 1 - i][8] = True

    # Place data bits with mask 0 ((r + c) % 2 == 0)
    bit_idx = 0
    col = size - 1
    upward = True
    while col > 0:
        if col == 6:
            col -= 1
        rows = range(size - 1, -1, -1) if upward else range(size)
        for r in rows:
            for dc in (0, -1):
                c = col + dc
                if not reserved[r][c]:
                    bit = all_bits[bit_idx] if bit_idx < len(all_bits) else 0
                    bit_idx += 1
                    masked = bit ^ (1 if (r + c) % 2 == 0 else 0)
                    matrix[r][c] = bool(masked)
        col -= 2
        upward = not upward

    # Write format bits for Level L + Mask 0
    fmt = _FORMAT_STRINGS_L[0]
    for i in range(15):
        bit = bool((fmt >> i) & 1)
        if i < 6:
            matrix[i][8] = bit
        elif i < 8:
            matrix[i + 1][8] = bit
        else:
            matrix[size - 15 + i][8] = bit

        if i < 8:
            matrix[8][size - 1 - i] = bit
        elif i < 9:
            matrix[8][15 - i] = bit
        else:
            matrix[8][14 - i] = bit

    return matrix


def render_qr_svg(text: str, box_size: int = 6, border: int = 2) -> str:
    """Render QR code as a crisp self-contained SVG string."""
    matrix = generate_qr_matrix(text)
    dim = len(matrix)
    total = (dim + border * 2) * box_size
    rects = []
    for r, row in enumerate(matrix):
        for c, cell in enumerate(row):
            if cell:
                x = (c + border) * box_size
                y = (r + border) * box_size
                rects.append(f'<rect x="{x}" y="{y}" width="{box_size}" height="{box_size}"/>')
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total} {total}" '
        f'width="180" height="180" shape-rendering="crispEdges">'
        f'<rect width="100%" height="100%" fill="#ffffff"/>'
        f'<g fill="#0a0a0f">{"".join(rects)}</g></svg>'
    )


def render_qr_ascii(text: str) -> str:
    """Render compact ASCII QR code for terminal launchers using half-blocks."""
    matrix = generate_qr_matrix(text)
    pad = 1
    size = len(matrix)
    padded = [[False] * (size + 2 * pad) for _ in range(pad)]
    for row in matrix:
        padded.append([False] * pad + row + [False] * pad)
    padded.extend([[False] * (size + 2 * pad) for _ in range(pad)])

    lines: list[str] = []
    for r in range(0, len(padded), 2):
        row_top = padded[r]
        row_bot = padded[r + 1] if r + 1 < len(padded) else [False] * len(row_top)
        chars = []
        for top, bot in zip(row_top, row_bot):
            if top and bot:
                chars.append(" ")
            elif top and not bot:
                chars.append("▄")
            elif not top and bot:
                chars.append("▀")
            else:
                chars.append("█")
        lines.append("".join(chars))
    return "\n".join(lines)
