#!/usr/bin/env python
"""Compress a BF16 diffusion-model safetensors into a ComfyUI-native DFloat11 file.

Runs without ComfyUI. Encoding is CPU-only (parallel per block); --verify
decodes every block with the HIP kernel and compares it bit-for-bit with the source.

  python df11_compress.py SRC.safetensors [-o DST] [--arch Anima] [--workers 6] [--verify]

Output keys use ComfyUI's diffusion_model naming (the source's prefix such as
"net." or "model.diffusion_model." is stripped), the same layout as the
mingyi456 DF11 files, plus __metadata__["dfloat11_config"] (arch, pattern,
original shapes), so the loader needs no detection hints.
"""
import argparse
import json
import multiprocessing as mp
import os
import re
import struct
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))  # .../nodes

import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

from dfloat11 import codec  # noqa: E402
from dfloat11.formats import ARCHS, normalize_names  # noqa: E402

_PREFIXES = ["", "model.diffusion_model.", "diffusion_model.", "net.", "model."]


def plan_blocks(keys, patterns):
    """-> (prefix, [(block, [weight keys in order], [sub names])])"""
    best = None
    for pre in _PREFIXES:
        names = [k[len(pre):] for k in keys if k.startswith(pre)]
        paths = set()
        for k in names:
            parts = k.split(".")
            for i in range(1, len(parts)):
                paths.add(".".join(parts[:i]))
        blocks = []
        for p in sorted(paths):
            for rx, spec in patterns.items():
                if re.fullmatch(rx, p):
                    blocks.append((p, normalize_names(spec)))
                    break
        if best is None or len(blocks) > len(best[1]):
            best = (pre, blocks)
    pre, blocks = best
    keyset = set(keys)
    plan = []
    for b, spec in blocks:
        if not spec:
            wk = [f"{pre}{b}.weight"]
            subs = [""]
        else:
            wk, subs = [], []
            for s, req in spec:
                k = f"{pre}{b}.{s}.weight"
                if k in keyset:
                    wk.append(k)
                    subs.append(s)
                elif req:
                    raise SystemExit(f"block {b}: required weight {k} missing from source")
        if any(k not in keyset for k in wk):
            continue
        plan.append((b, wk, subs))
    return pre, plan


def _encode_job(args):
    src, block, wkeys = args
    with safe_open(src, "pt") as st:
        ws = []
        for k in wkeys:
            t = st.get_tensor(k)
            if t.dtype != torch.bfloat16:
                raise ValueError(f"{k} is {t.dtype}; DF11 needs BF16 weights")
            ws.append(t.contiguous().view(torch.int16).numpy().view(np.uint16))
    shapes = [list(st_shape) for st_shape in (w.shape for w in ws)]
    t0 = time.time()
    d = codec.encode_block(ws)
    return block, wkeys, shapes, d, time.time() - t0, sum(w.size for w in ws)


def write_safetensors(path, tensors, metadata):
    """tensors: list of (name, numpy array or torch tensor). Streams in order."""
    header, offset, items = {}, 0, []
    for name, t in tensors:
        if isinstance(t, torch.Tensor):
            if t.dtype == torch.bfloat16:
                arr, dt = t.contiguous().view(torch.int16).numpy(), "BF16"
            else:
                arr = t.contiguous().numpy()
                dt = {np.dtype("float32"): "F32", np.dtype("float16"): "F16", np.dtype("int64"): "I64",
                      np.dtype("uint8"): "U8", np.dtype("int32"): "I32"}[arr.dtype]
        else:
            arr = np.ascontiguousarray(t)
            dt = {np.dtype("uint8"): "U8", np.dtype("int64"): "I64", np.dtype("uint16"): "BF16"}[arr.dtype]
        header[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [offset, offset + arr.nbytes]}
        offset += arr.nbytes
        items.append(arr)
    header["__metadata__"] = metadata
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for arr in items:
            f.write(memoryview(arr.reshape(-1).view(np.uint8)))
    os.replace(tmp, path)


def verify(dst, src, prefix):
    from dfloat11 import hip_backend as hb
    dev = torch.device("cuda")
    bad = 0
    with safe_open(dst, "pt") as d, safe_open(src, "pt") as s:
        meta = json.loads(d.metadata()["dfloat11_config"])
        for block, info in meta["blocks"].items():
            T = {k: d.get_tensor(f"{block}.{k}").to(dev) for k in ("luts", "encoded_exponent", "sign_mantissa",
                                                                   "output_positions", "gaps")}
            n = T["sign_mantissa"].numel()
            out = torch.empty(n, dtype=torch.bfloat16, device=dev)
            op = T["output_positions"].view(torch.int32).to(torch.int64)
            shm = hb.shared_mem_bytes(op, 512, T["luts"].shape[0])
            hb.launch_decode(T["luts"], T["encoded_exponent"], T["sign_mantissa"], T["output_positions"], T["gaps"],
                             out, T["luts"].shape[0], T["encoded_exponent"].numel(), n, shm)
            ref = torch.cat([s.get_tensor(f"{prefix}{k}").reshape(-1) for k in info["weights"]]).to(dev)
            same = torch.equal(out.view(torch.int16), ref.view(torch.int16))
            if not same:
                bad += 1
                print(f"  VERIFY FAIL {block}")
    print(f"verify: {len(meta['blocks']) - bad}/{len(meta['blocks'])} blocks bit-exact")
    return bad == 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("-o", "--out")
    ap.add_argument("--arch", choices=list(ARCHS), help="default: auto (most matching blocks)")
    ap.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args(argv)

    src = os.path.abspath(a.src)
    dst = a.out or os.path.splitext(src)[0] + "-DF11.safetensors"
    with safe_open(src, "pt") as st:
        keys = list(st.keys())

    archs = [a.arch] if a.arch else list(ARCHS)
    def score(ar):
        try:
            return len(plan_blocks(keys, ARCHS[ar]["patterns"])[1])
        except SystemExit:
            return 0
    scored = [(score(ar), ar) for ar in archs]
    n_blocks, arch = max(scored)
    if n_blocks == 0:
        raise SystemExit("no compressible blocks found for any known architecture")
    prefix, plan = plan_blocks(keys, ARCHS[arch]["patterns"])
    print(f"arch {arch}, prefix '{prefix}', {len(plan)} blocks, {a.workers} workers -> {dst}", flush=True)

    t0 = time.time()
    results = {}
    jobs = [(src, b, wk) for b, wk, _ in plan]
    ctx = mp.get_context("fork")
    with ctx.Pool(a.workers, maxtasksperchild=4) as pool:
        for i, (block, wkeys, shapes, d, dt, n) in enumerate(pool.imap_unordered(_encode_job, jobs), 1):
            results[block] = (wkeys, shapes, d)
            ratio = sum(d[k].nbytes for k in ("encoded_exponent", "sign_mantissa", "gaps", "output_positions")) / (2 * n)
            print(f"[{i}/{len(jobs)}] {block}: {n / 1e6:.1f}M in {dt:.1f}s, {ratio * 100:.1f}%", flush=True)

    compressed_keys = {k for wkeys, _, _ in results.values() for k in wkeys}
    tensors = []
    with safe_open(src, "pt") as st:
        for k in keys:
            if k in compressed_keys or not k.startswith(prefix):
                continue
            tensors.append((k[len(prefix):], st.get_tensor(k)))
    blocks_meta, shapes_meta = {}, {}
    for b, wk, subs in plan:
        wkeys, shapes, d = results[b]
        for s in codec_order():
            tensors.append((f"{b}.{s}", d[s]))
        rel = [k[len(prefix):] for k in wkeys]
        blocks_meta[b] = {"weights": rel}
        for k, shp in zip(rel, shapes):
            shapes_meta[k] = shp
    cfg = {"version": "0.5.0-zs", "arch": arch, "threads_per_block": 512, "bytes_per_thread": 8,
           "pattern_dict": {p: [n if isinstance(n, str) else n[0] for n in v] for p, v in ARCHS[arch]["patterns"].items()},
           "blocks": blocks_meta, "shapes": shapes_meta}
    write_safetensors(dst, tensors, {"dfloat11_config": json.dumps(cfg), "format": "pt"})
    src_sz, dst_sz = os.path.getsize(src), os.path.getsize(dst)
    print(f"done in {time.time() - t0:.0f}s: {src_sz / 1e9:.2f} GB -> {dst_sz / 1e9:.2f} GB ({dst_sz / src_sz * 100:.1f}%)",
          flush=True)
    if a.verify and not verify(dst, src, prefix):
        raise SystemExit(2)
    return dst


def codec_order():
    return ("luts", "encoded_exponent", "sign_mantissa", "output_positions", "gaps", "split_positions")


if __name__ == "__main__":
    main()
