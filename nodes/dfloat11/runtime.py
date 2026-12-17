"""DF11 runtime: per-block on-the-fly decode with optional decode-ahead.

Each compressed block keeps its Huffman-coded buffers resident. A forward
pre-hook decodes the whole block into a shared bf16 buffer and points the
sub-linears' `weight` at views of it. A forward hook drops those views again,
so nothing else (module.to, state_dict, ...) ever sees them.

decode_ahead: two buffers plus a side stream. In block N's pre-hook the decode
of the predicted next block is queued on the side stream into the other buffer.
That decode waits on the event recorded when that buffer's previous user
finished computing. The order is learned on the fly (last-seen successor). A
misprediction just costs one synchronous decode; weights are never wrong.
"""
import logging
import re

import torch

from . import hip_backend
from .formats import normalize_names

log = logging.getLogger("zs.dfloat11")

DF11_SUFFIXES = ("luts", "encoded_exponent", "sign_mantissa", "output_positions", "gaps", "split_positions")
THREADS_PER_BLOCK = 512
BYTES_PER_THREAD = 8


def is_df11_key(k):
    return k.rsplit(".", 1)[-1] in DF11_SUFFIXES


def _target_shape(m):
    if isinstance(m, torch.nn.Linear):
        return (m.out_features, m.in_features)
    if isinstance(m, torch.nn.Embedding):
        return (m.num_embeddings, m.embedding_dim)
    raise TypeError(f"DF11 target {type(m).__name__} is neither Linear nor Embedding")


class _Block:
    __slots__ = ("idx", "name", "module", "targets", "split_sizes", "n_elements", "n_bytes", "n_luts",
                 "shared_mem", "slot")


class DF11Runtime:
    def __init__(self, decode_ahead=True):
        self.decode_ahead = decode_ahead
        self.blocks = []
        self.compressed_weight_shapes = {}  # "path.weight" -> shape (relative to diffusion_model)
        self.max_elements = 0
        self._handles = []
        self.lora_merge = {}  # target module -> callable(w) merging LoRA in place after decode
        self._reset_state()

    # ---------------- state ----------------
    def _reset_state(self):
        self._bufs = {}          # device -> [tensor, tensor?]
        self._side = {}          # device -> side stream
        self._slot_free = {}     # (device, slot) -> event (buffer's last compute done)
        self._pending = {}       # block idx -> (slot, event)
        self._next_of = {}
        self._last_idx = None
        self._last_slot = 1

    def buffer_bytes(self):
        return self.max_elements * 2 * (2 if self.decode_ahead else 1)

    def compressed_bytes(self):
        total = 0
        for b in self.blocks:
            for s in DF11_SUFFIXES[:-1]:
                total += getattr(b.module, s).nbytes
        return total

    def release(self):
        """Free the decode buffers (call when the model leaves the GPU)."""
        if self._bufs:
            for dev in self._bufs:
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
        self._reset_state()

    # ---------------- attach ----------------
    def attach(self, diffusion_model, patterns, df_tensors, block_subs=None):
        """Install DF11 blocks into `diffusion_model`.

        patterns: {regex: names}; df_tensors: {"<block>.<suffix>": cpu tensor}
        block_subs: optional exact {block: [sub, ...]} from our own file metadata
        ("" = the block module itself); overrides the patterns.
        """
        by_block = {}
        for k, t in df_tensors.items():
            name, suffix = k.rsplit(".", 1)
            by_block.setdefault(name, {})[suffix] = t

        compiled = [(re.compile(p), normalize_names(n)) for p, n in patterns.items()]
        names_sorted = sorted(by_block)
        for i, n in enumerate(names_sorted):  # nested blocks would share decode slots
            if i + 1 < len(names_sorted) and names_sorted[i + 1].startswith(n + "."):
                raise ValueError(f"DF11: nested compressed blocks {n} / {names_sorted[i + 1]} are not supported")

        for idx, name in enumerate(names_sorted):
            parts = by_block[name]
            missing = [s for s in DF11_SUFFIXES if s not in parts]
            if missing:
                raise ValueError(f"DF11 block {name} is missing {missing}")
            if block_subs is not None and name in block_subs:
                spec = [(sub, True) for sub in block_subs[name] if sub] if any(block_subs[name]) else []
            else:
                spec = next((names for rx, names in compiled if rx.fullmatch(name)), None)
            if spec is None:
                raise ValueError(f"DF11 block {name} matches no pattern of this architecture")
            module = diffusion_model.get_submodule(name)

            targets = []
            if not spec:
                targets.append(("", module))
            else:
                for sub, required in spec:
                    try:
                        targets.append((sub, module.get_submodule(sub)))
                    except AttributeError:
                        if required:
                            raise ValueError(f"DF11 block {name}: required sub-module {sub} not found")

            split = [int(x) for x in parts["split_positions"].tolist()]
            n_el = int(parts["sign_mantissa"].numel())
            bounds = [0] + split + [n_el]
            sizes = [bounds[i + 1] - bounds[i] for i in range(len(bounds) - 1)]
            shapes = [_target_shape(m) for _, m in targets]
            want = [s[0] * s[1] for s in shapes]
            if sizes != want:
                raise ValueError(
                    f"DF11 block {name}: file splits {sizes} do not match module shapes {shapes} "
                    f"(targets {[t for t, _ in targets]}). Wrong pattern/order for this file?")

            b = _Block()
            b.idx, b.name, b.module = idx, name, module
            b.targets = [(m, shp) for (_, m), shp in zip(targets, shapes)]
            b.split_sizes = sizes
            b.n_elements = n_el
            b.n_bytes = int(parts["encoded_exponent"].numel())
            b.n_luts = int(parts["luts"].shape[0])
            op32 = parts["output_positions"].contiguous().view(torch.int32).to(torch.int64)
            b.shared_mem = hip_backend.shared_mem_bytes(op32, THREADS_PER_BLOCK, b.n_luts)
            b.slot = 0

            for s in DF11_SUFFIXES[:-1]:
                module.register_buffer(s, parts[s].contiguous(), persistent=False)
            for (sub, m), shp in zip(targets, shapes):
                m._parameters["weight"] = None
                path = f"{name}.{sub}" if sub else name
                self.compressed_weight_shapes[f"{path}.weight"] = shp

            self._handles.append(module.register_forward_pre_hook(self._make_pre_hook(b)))
            self._handles.append(module.register_forward_hook(self._make_post_hook(b)))
            self.blocks.append(b)
            self.max_elements = max(self.max_elements, n_el)
        log.info("DF11: attached %d compressed blocks, largest %.1f M params", len(self.blocks), self.max_elements / 1e6)

    # ---------------- decode ----------------
    def _buffers(self, dev):
        bufs = self._bufs.get(dev)
        if bufs is None:
            n = 2 if self.decode_ahead else 1
            bufs = [torch.empty(self.max_elements, dtype=torch.bfloat16, device=dev) for _ in range(n)]
            self._bufs[dev] = bufs
            if self.decode_ahead:
                self._side[dev] = torch.cuda.Stream(dev)
        return bufs

    def _decode(self, b, out, stream):
        m = b.module
        hip_backend.launch_decode(m.luts, m.encoded_exponent, m.sign_mantissa, m.output_positions, m.gaps, out,
                                  b.n_luts, b.n_bytes, b.n_elements, b.shared_mem, stream=stream,
                                  threads_per_block=THREADS_PER_BLOCK, bytes_per_thread=BYTES_PER_THREAD)

    def _make_pre_hook(self, b):
        def pre_hook(module, args):
            dev = module.luts.device
            if dev.type != "cuda":
                raise RuntimeError(f"DF11 block {b.name} ran on {dev}; DF11 decode needs the GPU")
            bufs = self._buffers(dev)
            cs = torch.cuda.current_stream(dev)

            p = self._pending.pop(b.idx, None)
            if p is not None:
                slot, ev = p
                cs.wait_event(ev)
            else:
                slot = 0 if not self.decode_ahead else 1 - self._last_slot
                # a side-stream decode may still be writing this slot
                for k, (s, e) in list(self._pending.items()):
                    if s == slot:
                        cs.wait_event(e)
                        del self._pending[k]
                self._decode(b, bufs[slot], cs)

            b.slot = slot
            buf = bufs[slot][:b.n_elements]
            off = 0
            for (m, shp), n in zip(b.targets, b.split_sizes):
                w = buf[off:off + n].view(shp)
                lm = self.lora_merge.get(m)
                if lm is not None:
                    lm(w)  # in-place LoRA merge into the fresh decode (see patcher._make_merge)
                m._parameters["weight"] = w
                off += n

            if self._last_idx is not None and self._last_idx != b.idx:
                self._next_of[self._last_idx] = b.idx
            self._last_idx = b.idx
            self._last_slot = slot

            if self.decode_ahead:
                nxt = self._next_of.get(b.idx)
                if nxt is not None and nxt != b.idx and nxt not in self._pending:
                    other = 1 - slot
                    for k in [k for k, (s, _) in self._pending.items() if s == other]:
                        del self._pending[k]  # stale; same side stream keeps ordering
                    side = self._side[dev]
                    free_ev = self._slot_free.get((dev, other))
                    if free_ev is not None:
                        side.wait_event(free_ev)
                    else:
                        side.wait_stream(cs)
                    self._decode(self.blocks[nxt], bufs[other], side)
                    ev = torch.cuda.Event()
                    ev.record(side)
                    self._pending[nxt] = (other, ev)
            return None
        return pre_hook

    def _make_post_hook(self, b):
        def post_hook(module, args, output):
            dev = module.luts.device
            if self.decode_ahead:
                ev = torch.cuda.Event()
                ev.record(torch.cuda.current_stream(dev))
                self._slot_free[(dev, b.slot)] = ev
            for m, _ in b.targets:
                m._parameters["weight"] = None
            return None
        return post_hook

    def decode_block_to(self, idx, device):
        """Testing helper: decode block idx synchronously into a fresh tensor."""
        b = self.blocks[idx]
        out = torch.empty(b.n_elements, dtype=torch.bfloat16, device=device)
        self._decode(b, out, torch.cuda.current_stream(device))
        return out
