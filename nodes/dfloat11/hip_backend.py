"""DFloat11 decode kernel launcher for ROCm, via HIPRTC + ctypes.

Ported from VX1D/DFloat11-ROCM (Apache-2.0) with these changes:
  * Linux-only library discovery that reuses the libamdhip64 torch already
    mapped (never a second HIP runtime in the process);
  * no global env side effects (the fork force-enabled PyTorch TunableOp);
  * explicit argtypes, LDS-limit check, cache keyed by arch + source + HIP version.
"""
import ctypes
import hashlib
import logging
import math
import os
import threading

import torch

log = logging.getLogger("zs.dfloat11")

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
_KERNEL_SRC = os.path.join(_PKG_DIR, "kernel", "decode_hip.cu")
_CACHE_DIR = os.path.join(_PKG_DIR, ".cache")

_lock = threading.Lock()
_hip = None
_hiprtc = None
_modules = {}    # device index -> (hipModule_t, hipFunction_t)
_lds_limit = {}  # device index -> bytes


class HipError(RuntimeError):
    pass


def is_available():
    return torch.cuda.is_available() and getattr(torch.version, "hip", None) is not None


def _loaded_lib_path(stem):
    """Path of an already-mapped shared library whose basename starts with `stem`."""
    try:
        with open("/proc/self/maps") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 6:
                    path = parts[-1]
                    if os.path.basename(path).startswith(stem):
                        return path
    except OSError:
        pass
    return None


def _candidate_dirs():
    dirs = []
    hip_path = _loaded_lib_path("libamdhip64.so")
    if hip_path:
        dirs.append(os.path.dirname(hip_path))
    try:
        import _rocm_sdk_core  # torch ROCm wheels ship the runtime here
        dirs.append(os.path.join(os.path.dirname(_rocm_sdk_core.__file__), "lib"))
    except ImportError:
        pass
    for var in ("ROCM_PATH", "HIP_PATH"):
        p = os.environ.get(var)
        if p:
            dirs.append(os.path.join(p, "lib"))
    return dirs


def _open_lib(names):
    tried = []
    for d in _candidate_dirs():
        for n in names:
            p = os.path.join(d, n)
            if os.path.exists(p):
                try:
                    return ctypes.CDLL(p), p
                except OSError as e:
                    tried.append(f"{p}: {e}")
    raise HipError(f"Could not load any of {names}. Tried: {tried or _candidate_dirs()}")


def _load_runtime():
    global _hip, _hiprtc
    if _hip is not None:
        return
    torch.cuda.init()  # make sure torch has mapped its HIP runtime first
    hip_path = _loaded_lib_path("libamdhip64.so")
    if hip_path:
        _hip = ctypes.CDLL(hip_path)  # same handle torch uses
    else:
        _hip, hip_path = _open_lib(["libamdhip64.so.7", "libamdhip64.so"])
    _hiprtc, rtc_path = _open_lib(["libhiprtc.so.7", "libhiprtc.so"])
    log.info("DF11 HIP backend: runtime %s, hiprtc %s", hip_path, rtc_path)

    vp, sz, ci, cu, cpp = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_uint, ctypes.c_char_p
    _hip.hipModuleLoadData.argtypes = [ctypes.POINTER(vp), vp]
    _hip.hipModuleGetFunction.argtypes = [ctypes.POINTER(vp), vp, cpp]
    _hip.hipModuleLaunchKernel.argtypes = [vp, cu, cu, cu, cu, cu, cu, cu, vp, ctypes.POINTER(vp), ctypes.POINTER(vp)]
    _hip.hipGetErrorString.argtypes = [ci]
    _hip.hipGetErrorString.restype = cpp
    _hip.hipGetDevice.argtypes = [ctypes.POINTER(ci)]
    _hip.hipSetDevice.argtypes = [ci]
    _hiprtc.hiprtcCreateProgram.argtypes = [ctypes.POINTER(vp), cpp, cpp, ci, vp, vp]
    _hiprtc.hiprtcCompileProgram.argtypes = [vp, ci, ctypes.POINTER(cpp)]
    _hiprtc.hiprtcGetProgramLogSize.argtypes = [vp, ctypes.POINTER(sz)]
    _hiprtc.hiprtcGetProgramLog.argtypes = [vp, ctypes.c_char_p]
    _hiprtc.hiprtcGetCodeSize.argtypes = [vp, ctypes.POINTER(sz)]
    _hiprtc.hiprtcGetCode.argtypes = [vp, ctypes.c_char_p]
    _hiprtc.hiprtcDestroyProgram.argtypes = [ctypes.POINTER(vp)]
    _hiprtc.hiprtcGetErrorString.argtypes = [ci]
    _hiprtc.hiprtcGetErrorString.restype = cpp


def _check_hip(err, what):
    if err != 0:
        msg = _hip.hipGetErrorString(err)
        raise HipError(f"{what} failed: {err} ({msg.decode() if msg else '?'})")


def _check_rtc(err, what):
    if err != 0:
        msg = _hiprtc.hiprtcGetErrorString(err)
        raise HipError(f"{what} failed: {err} ({msg.decode() if msg else '?'})")


def _compile(arch):
    with open(_KERNEL_SRC, "rb") as f:
        src = f.read()
    key = hashlib.sha256(src + arch.encode() + str(torch.version.hip).encode()).hexdigest()[:16]
    cached = os.path.join(_CACHE_DIR, f"decode_{arch.replace(':', '_')}_{key}.co")
    if os.path.exists(cached):
        with open(cached, "rb") as f:
            return f.read()

    prog = ctypes.c_void_p()
    _check_rtc(_hiprtc.hiprtcCreateProgram(ctypes.byref(prog), src, b"decode_hip.cu", 0, None, None),
               "hiprtcCreateProgram")
    opts = [f"--offload-arch={arch}".encode(), b"-O3"]
    c_opts = (ctypes.c_char_p * len(opts))(*opts)
    ret = _hiprtc.hiprtcCompileProgram(prog, len(opts), c_opts)
    if ret != 0:
        n = ctypes.c_size_t()
        _hiprtc.hiprtcGetProgramLogSize(prog, ctypes.byref(n))
        buf = ctypes.create_string_buffer(n.value + 1)
        _hiprtc.hiprtcGetProgramLog(prog, buf)
        _hiprtc.hiprtcDestroyProgram(ctypes.byref(prog))
        raise HipError(f"HIPRTC compile for {arch} failed ({ret}):\n{buf.value.decode(errors='replace')}")
    n = ctypes.c_size_t()
    _check_rtc(_hiprtc.hiprtcGetCodeSize(prog, ctypes.byref(n)), "hiprtcGetCodeSize")
    buf = ctypes.create_string_buffer(n.value)
    _check_rtc(_hiprtc.hiprtcGetCode(prog, buf), "hiprtcGetCode")
    _hiprtc.hiprtcDestroyProgram(ctypes.byref(prog))
    code = buf.raw
    os.makedirs(_CACHE_DIR, exist_ok=True)
    tmp = cached + ".tmp"
    with open(tmp, "wb") as f:
        f.write(code)
    os.replace(tmp, cached)
    log.info("DF11 HIP backend: compiled decode kernel for %s", arch)
    return code


def _get_function(device_index):
    fn = _modules.get(device_index)
    if fn is not None:
        return fn[1]
    with _lock:
        fn = _modules.get(device_index)
        if fn is not None:
            return fn[1]
        _load_runtime()
        props = torch.cuda.get_device_properties(device_index)
        arch = props.gcnArchName
        code = _compile(arch)
        prev = ctypes.c_int()
        _check_hip(_hip.hipGetDevice(ctypes.byref(prev)), "hipGetDevice")
        _check_hip(_hip.hipSetDevice(device_index), "hipSetDevice")
        try:
            # keep the code buffer alive for the lifetime of the module
            code_buf = ctypes.create_string_buffer(code, len(code))
            mod = ctypes.c_void_p()
            _check_hip(_hip.hipModuleLoadData(ctypes.byref(mod), ctypes.cast(code_buf, ctypes.c_void_p)),
                       "hipModuleLoadData")
            func = ctypes.c_void_p()
            _check_hip(_hip.hipModuleGetFunction(ctypes.byref(func), mod, b"decode"), "hipModuleGetFunction")
        finally:
            _hip.hipSetDevice(prev.value)
        _modules[device_index] = (mod, func, code_buf)
        _lds_limit[device_index] = int(getattr(props, "shared_memory_per_block", 65536) or 65536)
        return func


def shared_mem_bytes(output_positions_u32, threads_per_block, n_luts):
    """LDS bytes the kernel needs: accumulators + write buffer + LUTs."""
    op = output_positions_u32.to(torch.int64)
    max_chunk = int((op[1:] - op[:-1]).max().item()) if op.numel() > 1 else 0
    return threads_per_block * 4 + 4 + max_chunk * 2 + n_luts * 256


def launch_decode(luts, encoded_exponent, sign_mantissa, output_positions, gaps, output,
                  n_luts, n_bytes, n_elements, shared_mem, stream=None,
                  threads_per_block=512, bytes_per_thread=8):
    """Decode one DF11 block into `output` (bf16, >= n_elements) on `stream`.

    `shared_mem` must already include the LUT bytes (see shared_mem_bytes).
    All tensors must be on the same HIP device.
    """
    dev = output.device.index
    func = _get_function(dev)
    if shared_mem > _lds_limit[dev]:
        raise HipError(f"DF11 block needs {shared_mem} B of LDS, device limit is {_lds_limit[dev]} B")
    if stream is None:
        stream = torch.cuda.current_stream(output.device)
    blocks = int(math.ceil(n_bytes / (threads_per_block * bytes_per_thread)))

    args = [
        ctypes.c_void_p(luts.data_ptr()),
        ctypes.c_void_p(encoded_exponent.data_ptr()),
        ctypes.c_void_p(sign_mantissa.data_ptr()),
        ctypes.c_void_p(output_positions.data_ptr()),
        ctypes.c_void_p(gaps.data_ptr()),
        ctypes.c_void_p(output.data_ptr()),
        ctypes.c_int(n_luts), ctypes.c_int(n_bytes), ctypes.c_int(n_elements),
    ]
    params = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.pointer(a), ctypes.c_void_p) for a in args])
    _check_hip(_hip.hipModuleLaunchKernel(func, blocks, 1, 1, threads_per_block, 1, 1, shared_mem,
                                          ctypes.c_void_p(stream.cuda_stream), params, None),
               "hipModuleLaunchKernel")
