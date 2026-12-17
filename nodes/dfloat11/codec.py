"""DFloat11 codec helpers.

Phase A: a slow, sequential pure-Python reference decoder used to check the HIP
kernel on real files. It walks the same LUT format as the kernel, but decodes
one 512-thread chunk serially from its start bit. That exercises the
gaps/output_positions layout independently of the kernel's parallel prefix sum.

The LUT format (from upstream dfloat11_utils.get_luts, Apache-2.0):
  luts[k, byte] is either a symbol (exponent value < 240) or a pointer 256-j
  to sub-table j for longer codes; the last row luts[-1, sym] holds each
  symbol's code length in bits.
"""
import numpy as np


def _decode_symbol(luts, window32):
    """Decode one symbol from the top bits of a 32-bit window -> (symbol, nbits)."""
    d = int(luts[0, (window32 >> 24) & 0xFF])
    if d >= 240:
        d = int(luts[256 - d, (window32 >> 16) & 0xFF])
        if d >= 240:
            d = int(luts[256 - d, (window32 >> 8) & 0xFF])
            if d >= 240:
                d = int(luts[256 - d, window32 & 0xFF])
    return d, int(luts[-1, d])


def reference_decode_chunk(luts, encoded, sign_mantissa, output_positions_u32, gaps_packed,
                           chunk, threads_per_block=512, bytes_per_thread=8):
    """Decode chunk `chunk` (one kernel workgroup) serially. Returns uint16 bf16 bits."""
    luts = np.asarray(luts, dtype=np.uint8)
    encoded = np.asarray(encoded, dtype=np.uint8)
    op = np.asarray(output_positions_u32, dtype=np.int64)
    start_out, end_out = int(op[chunk]), int(op[chunk + 1])
    n_out = end_out - start_out

    first_thread = chunk * threads_per_block
    # gaps are 5-bit big-endian fields, one per thread
    bitpos = first_thread * 5
    gbits = np.unpackbits(np.asarray(gaps_packed, dtype=np.uint8)[bitpos // 8: bitpos // 8 + 2])
    gap = int("".join(map(str, gbits[bitpos % 8: bitpos % 8 + 5])), 2)

    start_bit = first_thread * bytes_per_thread * 8 + gap
    # pull enough bytes: worst case 32 bits per symbol
    byte0 = start_bit // 8
    need = (n_out * 32) // 8 + 16
    raw = encoded[byte0: byte0 + need]
    stream = int.from_bytes(raw.tobytes(), "big")
    total_bits = len(raw) * 8
    pos = start_bit - byte0 * 8

    exps = np.empty(n_out, dtype=np.uint16)
    for i in range(n_out):
        shift = total_bits - pos - 32
        window = (stream >> shift) & 0xFFFFFFFF if shift >= 0 else (stream << -shift) & 0xFFFFFFFF
        sym, nbits = _decode_symbol(luts, window)
        exps[i] = sym
        pos += nbits

    sm = np.asarray(sign_mantissa[start_out:end_out], dtype=np.uint16)
    return ((sm & 0x80) << 8) | (exps << 7) | (sm & 0x7F)


# --------------------------------------------------------------------------
# Encoder (phase B)
# --------------------------------------------------------------------------
import heapq


def huffman_lengths(freqs):
    """freqs: {symbol: count} -> {symbol: code length}. Plain Huffman."""
    if len(freqs) == 1:
        return {next(iter(freqs)): 1}
    heap = [(f, i, (s,)) for i, (s, f) in enumerate(sorted(freqs.items()))]
    heapq.heapify(heap)
    lengths = {s: 0 for s in freqs}
    uid = len(heap)
    while len(heap) > 1:
        f1, _, a = heapq.heappop(heap)
        f2, _, b = heapq.heappop(heap)
        for s in a + b:
            lengths[s] += 1
        heapq.heappush(heap, (f1 + f2, uid, a + b))
        uid += 1
    return lengths


def limited_lengths(freqs, max_len=32):
    """Huffman lengths capped at max_len, using the upstream trick of flattening
    the rarest symbols' counts to 1 until the tree is shallow enough."""
    lengths = huffman_lengths(freqs)
    k = 2
    keys = list(freqs)
    vals = np.array([freqs[s] for s in keys])
    while max(lengths.values()) > max_len:
        rare = [keys[i] for i in np.argpartition(vals, min(k, len(keys) - 1))[:k]]
        f2 = dict(freqs)
        for s in rare:
            f2[s] = 1
        lengths = huffman_lengths(f2)
        k += 1
    return lengths


def canonical_codes(lengths):
    """{symbol: length} -> {symbol: (length, code)} canonical (complete) prefix code."""
    code = 0
    prev = 0
    out = {}
    for s, l in sorted(lengths.items(), key=lambda x: (x[1], x[0])):
        code <<= (l - prev)
        out[s] = (l, code)
        code += 1
        prev = l
    return out


def build_luts(table):
    """Port of upstream dfloat11_utils.get_luts (Apache-2.0, Tianyi Zhang).
    table: {symbol: (bits, code)} -> uint8 [n_luts + 1, 256]."""
    prefixes = [""]
    for key, (bits, val) in table.items():
        prefix = bin(val)[2:].rjust(bits, "0")[:((bits - 1) // 8 * 8)]
        if prefix not in prefixes:
            prefixes.append(prefix)
    prefixes.sort(key=len)
    if len(prefixes) > 16:
        raise ValueError(f"DF11 code needs {len(prefixes)} LUTs (> 16)")
    luts = np.zeros((len(prefixes), 256), dtype=np.uint8)
    for pi, p in enumerate(prefixes):
        bytes_dict = {}
        pl = len(p) // 8
        for key, (bits, val) in table.items():
            bin_val = bin(val)[2:].rjust(bits, "0")
            if bin_val.startswith(p):
                if (bits - 1) // 8 == pl:
                    dict_key = int(bin_val[(pl * 8):].ljust(8, "0"), 2)
                    dict_value = key
                else:
                    dict_key = int(bin_val[(pl * 8):(pl * 8 + 8)], 2)
                    dict_value = 256 - prefixes.index(bin_val[:(pl * 8 + 8)])
                if dict_key in bytes_dict and bytes_dict[dict_key] != dict_value:
                    raise ValueError(f"LUT conflict at {dict_key}")
                bytes_dict[dict_key] = dict_value
        curr = None
        for i in range(256):
            if i in bytes_dict:
                curr = bytes_dict[i]
            if curr is None:
                raise ValueError("incomplete prefix code")
            luts[pi, i] = curr
    lens = np.zeros((1, 256), dtype=np.uint8)
    for key, (bits, _) in table.items():
        lens[0, key] = bits
    return np.concatenate((luts, lens), axis=0)


def _layout(L, n_bytes, threads_per_block, bytes_per_thread):
    """gaps (packed 5-bit) and output_positions (uint32) from code lengths."""
    starts = np.cumsum(L, dtype=np.int64) - L
    chunk_bits = 8 * bytes_per_thread
    n_blocks = -(-n_bytes // (threads_per_block * bytes_per_thread))
    n_threads = n_blocks * threads_per_block
    t_starts = np.arange(n_threads, dtype=np.int64) * chunk_bits
    idx = np.searchsorted(starts, t_starts, side="left")
    gaps = np.zeros(n_threads, dtype=np.uint8)
    ok = idx < len(starts)
    g = starts[idx[ok]] - t_starts[ok]
    inside = g < chunk_bits
    gaps_ok = np.where(inside, g, 0).astype(np.uint8)
    gaps[ok] = gaps_ok
    if gaps.max(initial=0) >= 32:
        raise ValueError("gap >= 32 bits; code longer than 32 bits?")
    b_starts = np.arange(n_blocks, dtype=np.int64) * (threads_per_block * chunk_bits)
    op = np.searchsorted(starts, b_starts, side="left").astype(np.uint32)
    op = np.append(op, np.uint32(len(L)))
    gbits = np.unpackbits(gaps[:, None], axis=1)[:, 3:].reshape(-1)  # 5 LSBs, MSB first
    gaps_packed = np.append(np.packbits(gbits), np.uint8(0))         # +1 pad byte: kernel reads t*5/8+1
    return gaps_packed, op


def encode_block(weights_bf16_bits, threads_per_block=512, bytes_per_thread=8, chunk=1 << 23):
    """weights_bf16_bits: list of uint16 numpy arrays (bf16 bit patterns) -> dict of DF11 arrays."""
    sizes = [w.size for w in weights_bf16_bits]
    W = np.concatenate([w.reshape(-1) for w in weights_bf16_bits]).astype(np.uint16, copy=False)
    exps = ((W >> 7) & 0xFF).astype(np.uint8)
    sm = (((W >> 8) & 0x80) | (W & 0x7F)).astype(np.uint8)
    del W
    counts = np.bincount(exps, minlength=256)
    freqs = {int(s): int(c) for s, c in enumerate(counts) if c}
    if max(freqs) >= 240:
        raise ValueError("exponent >= 240 present (|w| >= 2^113?); the DF11 LUT format cannot encode it")
    table = canonical_codes(limited_lengths(freqs, 32))
    luts = build_luts(table)

    code_len = np.zeros(256, dtype=np.uint8)
    code_val = np.zeros(256, dtype=np.uint64)
    for s, (l, c) in table.items():
        code_len[s] = l
        code_val[s] = c
    L = code_len[exps]
    total_bits = int(L.sum(dtype=np.int64))
    n_bytes = -(-total_bits // 8)

    bits = np.zeros(n_bytes * 8, dtype=np.uint8)
    pos = 0
    for a in range(0, exps.size, chunk):
        e = exps[a:a + chunk]
        l = code_len[e].astype(np.int64)
        v = code_val[e]
        st = np.cumsum(l) - l
        nb = int(st[-1] + l[-1])
        rep = np.repeat(np.arange(e.size, dtype=np.int64), l)
        k = np.arange(nb, dtype=np.int64) - st[rep]
        bits[pos:pos + nb] = ((v[rep] >> (l[rep] - 1 - k).astype(np.uint64)) & np.uint64(1)).astype(np.uint8)
        pos += nb
    encoded = np.packbits(bits)
    del bits

    gaps, op = _layout(L, n_bytes, threads_per_block, bytes_per_thread)
    split = np.cumsum(np.array(sizes, dtype=np.int64))[:-1]
    return {
        "luts": luts,
        "encoded_exponent": encoded,
        "sign_mantissa": sm,
        "output_positions": op.view(np.uint8),
        "gaps": gaps,
        "split_positions": split,
    }
