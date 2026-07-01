from __future__ import annotations
import copy
import json
import random
import re
import time
import base64
from io import BytesIO

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

import requests
from PIL import Image
import numpy as np
from server import PromptServer
from aiohttp import web
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# In-memory chat sessions (for ZsUnslothChat)
# ---------------------------------------------------------------------------

@dataclass
class _ChatSession:
    messages: list[dict] = field(default_factory=list)


_CHAT_SESSIONS: dict[str, _ChatSession] = {}

# token cache: url → (bearer_token, expires_at_unix)
_TOKEN_CACHE: dict[str, tuple[str, float]] = {}


def _root(url: str) -> str:
    """Strip any trailing /api so we always have the bare server root."""
    u = url.rstrip("/")
    return u[:-4] if u.endswith("/api") else u


def _login(url: str, password: str, force: bool = False) -> str:
    """Exchange the Unsloth Studio web UI password for a Bearer token.

    `force=True` skips the cache read (but still refreshes it on success) —
    used when the caller knows the previously cached token was rejected, or
    when the user explicitly asked to reconnect. Without this, a stale
    23h-cached token from before an Unsloth Studio restart would keep being
    replayed even after re-entering the correct password.
    """
    root = _root(url)
    now = time.time()
    if not force:
        cached = _TOKEN_CACHE.get(root)
        if cached and cached[1] > now + 60:
            return cached[0]
    resp = requests.post(
        f"{root}/api/auth/login",
        json={"username": "unsloth", "password": password},
        timeout=10,
    )
    if resp.status_code != 200:
        detail = resp.json().get("detail", resp.text)
        raise ValueError(f"Unsloth Studio login failed: {detail}")
    data = resp.json()
    token = data.get("access_token") or data.get("token") or data.get("key") or ""
    if not token:
        raise ValueError(f"Unsloth Studio login returned no token. Response: {data}")
    _TOKEN_CACHE[root] = (token, now + 82800)  # cache ~23 h
    return token


def _invalidate_token(url: str) -> None:
    _TOKEN_CACHE.pop(_root(url), None)


def _resolve_token(connectivity: dict, force: bool = False) -> str:
    """Return a ready-to-use Bearer token from api_key or password."""
    api_key = (connectivity.get("api_key") or "").strip()
    if api_key:
        return api_key
    password = (connectivity.get("password") or "").strip()
    if password:
        return _login(connectivity["url"], password, force=force)
    return ""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _retry(fn, retries=3, backoff=2):
    last_exc = None
    for attempt in range(retries + 1):
        try:
            resp = fn()
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(backoff ** attempt)
                continue
            return resp
        except requests.RequestException as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(backoff ** attempt)
    if last_exc:
        raise last_exc
    raise RuntimeError("Request failed after retries")


def _build_headers(api_key: str) -> dict:
    h = {"Content-Type": "application/json"}
    if api_key.strip():
        h["Authorization"] = f"Bearer {api_key.strip()}"
    return h


def _image_to_b64(tensor) -> str:
    if tensor.ndim == 4:
        tensor = tensor[0]
    np_img = (tensor.cpu().numpy() * 255).clip(0, 255).astype("uint8")
    pil_img = Image.fromarray(np_img)
    if pil_img.mode == "RGBA":
        bg = Image.new("RGBA", pil_img.size, (255, 255, 255, 255))
        bg.paste(pil_img, mask=pil_img.split()[3])
        pil_img = bg.convert("RGB")
    buf = BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _images_to_content(tensor) -> list[dict]:
    """Convert a batch IMAGE tensor to OpenAI vision content blocks."""
    if tensor is None:
        return []
    blocks = []
    imgs = tensor if tensor.ndim == 4 else tensor.unsqueeze(0)
    for i in range(imgs.shape[0]):
        b64 = _image_to_b64(imgs[i])
        blocks.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{b64}"},
        })
    return blocks


def _apply_options(payload: dict, options: dict | None):
    if not options:
        return
    mapping = {
        "enable_temperature": "temperature",
        "enable_top_p":       "top_p",
        "enable_top_k":       "top_k",
        "enable_min_p":       "min_p",
        "enable_repeat_penalty": "repeat_penalty",
        "enable_max_tokens":  "max_tokens",
        "enable_seed":        "seed",
    }
    for enabler, key in mapping.items():
        if options.get(enabler):
            payload[key] = options[key]

    # Thinking / reasoning control (Unsloth-specific x-unsloth params)
    thinking_mode = options.get("thinking_mode", "default")
    if thinking_mode == "enabled":
        payload["enable_thinking"] = True
    elif thinking_mode == "disabled":
        payload["enable_thinking"] = False

    effort = options.get("reasoning_effort", "default")
    if effort != "default":
        payload["reasoning_effort"] = effort


def _extract_text(data: dict, node: str, strip_thinking: bool = True) -> str:
    choices = data.get("choices") or []
    if not choices:
        err = data.get("error") or {}
        if err:
            raise RuntimeError(f"[{node}] API error: {err.get('message', str(err))}")
        raise RuntimeError(f"[{node}] No choices in response: {json.dumps(data)}")
    choice = choices[0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    if isinstance(content, list):
        content = " ".join(b.get("text", "") for b in content if b.get("type") == "text")
    if strip_thinking:
        content = _THINK_RE.sub("", content).strip()
    if content.strip():
        return content.strip()
    reason = choice.get("finish_reason", "unknown")
    if reason == "length":
        raise RuntimeError(f"[{node}] max_tokens exhausted — increase max_tokens and retry.")
    # If thinking was stripped and nothing remains, the model only produced reasoning
    if strip_thinking:
        raise RuntimeError(f"[{node}] Response contained only <think> content. Disable strip_thinking in Options to see raw output.")
    raise RuntimeError(f"[{node}] Empty response (finish_reason={reason!r}). Enable debug=True.")


class _UnslothAuthError(RuntimeError):
    """Raised when Unsloth Studio rejects the current bearer token (401)."""


def _unload_model(url: str, model: str, headers: dict) -> None:
    """Call POST /api/inference/unload to free VRAM after generation.
    Failures are logged but never propagate — the generation already succeeded.
    """
    try:
        resp = requests.post(
            f"{url}/api/inference/unload",
            headers=headers,
            json={"model_path": model},
            timeout=30,
        )
        if resp.ok:
            print(f"[Unsloth] Model unloaded: {model}")
        else:
            print(f"[Unsloth] Unload returned {resp.status_code}: {resp.text[:200]}")
    except Exception as exc:
        print(f"[Unsloth] Unload failed (non-fatal): {exc}")


def _ensure_model_loaded(url: str, model: str, headers: dict, chat_template: str = "") -> None:
    """Call POST /api/inference/load before chat completions.

    Unsloth Studio requires an explicit load step.  If the model is already
    active (and the chat_template hasn't changed) the endpoint returns
    status='already_loaded' in <1 s, so calling this unconditionally is safe.
    First-time loads may download several GB and can take minutes — hence the
    10-minute timeout.

    Recovery: large safetensors models loaded via Unsloth's Python backend can
    trigger a 300s IPC timeout in Unsloth Studio's internal orchestrator even
    when the model subprocess has fully loaded.  After a 500/timeout error we
    check /api/inference/status — if the model is actually active we proceed.
    """
    import os as _os
    payload: dict = {"model_path": model}
    if chat_template.strip():
        payload["chat_template_override"] = chat_template.strip()
    try:
        resp = requests.post(
            f"{url}/api/inference/load",
            headers=headers,
            json=payload,
            timeout=600,
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"[Unsloth] Could not reach /api/inference/load: {exc}") from exc

    if resp.status_code == 401:
        raise _UnslothAuthError("[Unsloth] Authentication failed when loading model.")

    if resp.ok:
        status = resp.json().get("status", "")
        if status != "already_loaded":
            print(f"[Unsloth] Model loaded: {model} (status={status!r})")
        return

    # --- Non-OK response ---
    try:
        detail = resp.json().get("detail", resp.text)
    except Exception:
        detail = resp.text

    is_timeout = "timeout" in detail.lower()

    if is_timeout:
        # The orchestrator IPC watchdog fired (default 300s with no heartbeat
        # from the subprocess) even though the subprocess may be fully ready.
        # Check the live inference status before giving up.
        model_basename = _os.path.basename(model).lower()

        def _id_matches(candidate: str) -> bool:
            c = candidate.lower()
            return (c == model.lower()
                    or _os.path.basename(c) == model_basename
                    or c.split("/")[-1] == model_basename)

        try:
            st = requests.get(f"{url}/api/inference/status", headers=headers, timeout=10)
            if st.ok:
                st_data = st.json()
                active_id = (st_data.get("model_identifier") or "").lower()
                loaded_ids = [m.lower() for m in st_data.get("loaded", [])]
                if _id_matches(active_id) or any(_id_matches(m) for m in loaded_ids):
                    print(f"[Unsloth] Load IPC timed out but model is active — proceeding.")
                    return
        except Exception:
            pass

        raise RuntimeError(
            f"[Unsloth] Model load timed out for {model!r}. "
            "Unsloth Studio's internal orchestrator (300 s heartbeat timeout) gave up "
            "before the model subprocess replied — this affects large safetensors models "
            "that stop sending IPC messages while loading checkpoint shards. "
            "Try loading the model in the Unsloth Studio web UI first, then re-run "
            "the node (it will detect 'already_loaded' and skip the load step)."
        )

    raise RuntimeError(f"[Unsloth] Failed to load {model!r}: {detail}")


def _run_chat_completion(connectivity: dict, payload: dict, chat_template: str, timeout: int):
    """Ensure the model is loaded and POST /v1/chat/completions.

    Retries once with a forced re-login if the token is rejected (401) and a
    password is available — covers the case where Unsloth Studio was
    restarted and invalidated sessions while our client-side token cache
    still held the old (now-stale) bearer token. The retry logs in fresh
    with just the password, bypassing `api_key` even if one is also set:
    `_resolve_token` always prefers `api_key`, so if that's the credential
    that went stale, re-resolving from the same connectivity dict would just
    hand back the same rejected key instead of actually refreshing anything.
    Raw api_key-only auth (no password) has nothing to refresh, so those
    401s propagate immediately.
    """
    url = connectivity["url"]
    model = connectivity["model"]

    def _attempt(creds: dict, force_login: bool):
        api_key = _resolve_token(creds, force=force_login)
        headers = _build_headers(api_key)
        _ensure_model_loaded(url, model, headers, chat_template)
        resp = _retry(lambda: requests.post(
            f"{url}/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=timeout,
        ))
        if resp.status_code == 401:
            raise _UnslothAuthError(f"[Unsloth] Authentication failed calling {url}/v1/chat/completions.")
        return headers, resp

    try:
        return _attempt(connectivity, force_login=False)
    except _UnslothAuthError:
        password = (connectivity.get("password") or "").strip()
        if not password:
            raise
        _invalidate_token(url)
        return _attempt({"url": url, "password": password}, force_login=True)


# ---------------------------------------------------------------------------
# ComfyUI server route — fetches model lists from Unsloth Studio
# Returns {local: [...], hub: [...]} where:
#   local = models already on disk (/api/models/local)
#   hub   = Unsloth's curated downloadable list (/api/models/list → default_models)
#           minus any already present in local (no duplicates)
# ---------------------------------------------------------------------------

@PromptServer.instance.routes.post("/zs_unsloth/get_models")
async def _zs_unsloth_get_models(request):
    data = await request.json()
    url = _root(data.get("url", "http://127.0.0.1:8888"))
    api_key = (data.get("api_key") or "").strip()
    password = (data.get("password") or "").strip()
    try:
        if not api_key and password:
            # Reconnect means "get me a working session now" — bypass the
            # cache so a stale token from before a Studio restart can't be
            # silently replayed.
            api_key = _login(url, password, force=True)
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

        # --- local models (already on disk) ---
        local_resp = requests.get(f"{url}/api/models/local", headers=headers, timeout=10)
        if local_resp.status_code == 401:
            return web.json_response(
                {"error": "auth_required",
                 "message": "Authentication failed. Enter your Unsloth Studio web UI password in the password field, or generate an API key in Studio Settings → API Keys."},
                status=401,
            )
        local_resp.raise_for_status()

        # Classify models from /api/models/local into three buckets:
        #   path_ids   — absolute-path entries (models_dir, lmstudio): intentional
        #                LLM downloads; use disk directly, no network activity.
        #   hf_ids     — HF repo IDs (source=hf_cache): can trigger network checks;
        #                also polluted with every tiny model ComfyUI has downloaded
        #                (CLIP, aesthetic, SAM2, BERT…).
        #   ollama_ids — Ollama-linked blobs: may not load in llama.cpp.
        path_ids: list = []
        hf_ids: list = []
        ollama_ids: list = []
        for m in local_resp.json().get("models", []):
            mid = m.get("id")
            if not mid:
                continue
            model_id_field = m.get("model_id") or ""
            path_field = m.get("path") or ""
            source = m.get("source") or ""
            if model_id_field.startswith("ollama/") or "ollama_links" in path_field:
                ollama_ids.append(mid)
            elif mid.startswith("/") or source in ("models_dir", "lmstudio"):
                path_ids.append(mid)
            else:
                hf_ids.append(mid)

        # Deduplicate: if an absolute-path entry's directory/file name matches
        # an HF repo's model-name segment (case-insensitive), the path version
        # is authoritative — drop the HF ID to avoid a redundant download.
        import os as _os
        path_basenames = {_os.path.basename(p).lower() for p in path_ids}
        hf_ids = [
            mid for mid in hf_ids
            if mid.split("/")[-1].lower() not in path_basenames
        ]

        # Combine: path_ids are "local (on disk)" — they load from disk with no
        # network hit. hf_ids are a separate "HF cache" sub-group shown below
        # local paths, since they may include noise (CLIP, aesthetic scorers…).
        local_ids = path_ids

        # --- hub / downloadable models ---
        hub_ids: list = []
        try:
            hub_resp = requests.get(f"{url}/api/models/list", headers=headers, timeout=10)
            hub_resp.raise_for_status()
            raw_hub = hub_resp.json().get("default_models", [])
            known = set(path_ids) | set(hf_ids) | set(ollama_ids)
            hub_ids = [m for m in raw_hub if m and m not in known]
        except Exception:
            pass  # hub list is supplementary; keep going with local-only

        return web.json_response({
            "local":  local_ids,   # absolute paths — safe, no download
            "hf":     hf_ids,      # HF cache repo IDs — may trigger download / noisy
            "hub":    hub_ids,     # curated downloadable list
            "ollama": ollama_ids,  # Ollama blobs — may not load in llama.cpp
        })
    except requests.RequestException as exc:
        return web.json_response({"error": str(exc)}, status=503)
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)


# ---------------------------------------------------------------------------
# Node 1 — ZsUnslothConnectivity
# ---------------------------------------------------------------------------

class ZsUnslothConnectivity:
    CATEGORY = "Zs/Unsloth"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "url": ("STRING", {
                    "default": "http://127.0.0.1:8888",
                    "multiline": False,
                    "tooltip": "Base URL of your running Unsloth Studio server (e.g. http://127.0.0.1:8888)",
                }),
                "model": ([""], {
                    "tooltip": "Model loaded in Unsloth Studio. Click 'Reconnect' to refresh the list.",
                }),
                "password": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": "Your Unsloth Studio web UI password. Used to auto-obtain a Bearer token. Leave blank if you fill api_key instead.",
                }),
                "api_key": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": "Manually generated API key (sk-unsloth-…) from Studio Settings → API Keys. Leave blank if you use password instead.",
                }),
                "chat_template": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "tooltip": "Optional Jinja2 chat template to override the model's built-in template at load time. Leave blank to use the model's default. Changes here trigger a model reload.",
                }),
            },
        }

    RETURN_TYPES = ("UNSLOTH_CONNECTIVITY",)
    RETURN_NAMES = ("connection",)
    FUNCTION = "execute"

    @classmethod
    def VALIDATE_INPUTS(cls, model="", **kwargs):
        # The model list is populated dynamically by the JS frontend, so the
        # static list is just [""] as a placeholder. Accept any saved value here;
        # the separator-string check in execute() handles invalid selections.
        if model and model.startswith("──"):
            return "Select an actual model from the dropdown, not a section header."
        return True

    def execute(self, url, model, password, api_key, chat_template=""):
        return ({"url": _root(url), "model": model, "password": password,
                 "api_key": api_key, "chat_template": chat_template},)


# ---------------------------------------------------------------------------
# Node 2 — ZsUnslothOptions
# ---------------------------------------------------------------------------

class ZsUnslothOptions:
    CATEGORY = "Zs/Unsloth"

    @classmethod
    def INPUT_TYPES(cls):
        seed = random.randint(1, 2 ** 31)
        return {
            "required": {
                "enable_temperature": ("BOOLEAN", {"default": False}),
                "temperature": ("FLOAT", {
                    "default": 0.6, "min": 0.0, "max": 2.0, "step": 0.05,
                    "tooltip": "Randomness of the output. 0.6 is recommended for stability; higher = more creative.",
                }),
                "enable_top_p": ("BOOLEAN", {"default": False}),
                "top_p": ("FLOAT", {
                    "default": 0.95, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Nucleus sampling — only tokens whose cumulative probability ≤ top_p are considered.",
                }),
                "enable_top_k": ("BOOLEAN", {"default": False}),
                "top_k": ("INT", {
                    "default": 20, "min": 0, "max": 200, "step": 1,
                    "tooltip": "Limits each step to the top-k most likely tokens. 0 = disabled.",
                }),
                "enable_min_p": ("BOOLEAN", {"default": False}),
                "min_p": ("FLOAT", {
                    "default": 0.05, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Minimum probability relative to the top token. Filters out low-quality candidates.",
                }),
                "enable_repeat_penalty": ("BOOLEAN", {"default": False}),
                "repeat_penalty": ("FLOAT", {
                    "default": 1.1, "min": 1.0, "max": 2.0, "step": 0.05,
                    "tooltip": "Penalises tokens that have already appeared. 1.0 = no penalty.",
                }),
                "enable_max_tokens": ("BOOLEAN", {"default": False}),
                "max_tokens": ("INT", {
                    "default": 2048, "min": 1, "max": 32768, "step": 1,
                    "tooltip": "Maximum number of tokens the model may generate in its response.",
                }),
                "enable_seed": ("BOOLEAN", {"default": False}),
                "seed": ("INT", {
                    "default": seed, "min": 0, "max": 2 ** 31, "step": 1,
                    "tooltip": "Random seed for reproducible outputs. Only sent to the API when enable_seed is on.",
                }),
                "debug": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Print the full request payload and raw response to the ComfyUI console.",
                }),
                "unload_after_use": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Unload the model from VRAM immediately after generation. Useful in workflows where diffusion or other GPU nodes run after the LLM step. The next run will reload the model automatically.",
                }),
                "strip_thinking": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Remove <think>…</think> reasoning blocks from the output so only the final answer is returned. Disable to see the model's full chain of thought.",
                }),
                "thinking_mode": (["default", "enabled", "disabled"], {
                    "tooltip": "'default' leaves thinking as the model's built-in behaviour. 'enabled' activates reasoning mode (enable_thinking=true). 'disabled' turns off chain-of-thought generation. Only affects models that support thinking mode (QwQ, DeepSeek-R1, Qwen3, etc.).",
                }),
                "reasoning_effort": (["default", "none", "low", "medium", "high", "max"], {
                    "tooltip": "Reasoning budget for models that support it. 'default' sends nothing. 'none' is equivalent to thinking_mode=disabled. Higher levels trade speed for quality. Supported by OpenAI-compatible reasoning models and Unsloth's own templates.",
                }),
            },
        }

    RETURN_TYPES = ("UNSLOTH_OPTIONS",)
    RETURN_NAMES = ("options",)
    FUNCTION = "execute"

    def execute(self, **kwargs):
        return (kwargs,)


# ---------------------------------------------------------------------------
# Node 3 — ZsUnslothGenerate (single-shot)
# ---------------------------------------------------------------------------

class ZsUnslothGenerate:
    CATEGORY = "Zs/Unsloth"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "system": ("STRING", {
                    "multiline": True,
                    "default": "You are a helpful assistant.",
                    "tooltip": "System prompt that sets the model's role and behaviour.",
                }),
                "prompt": ("STRING", {
                    "multiline": True,
                    "default": "Describe this image.",
                    "tooltip": "User message sent to the model.",
                }),
                "format": (["text", "json"], {
                    "tooltip": "'json' instructs the model to respond with valid JSON (response_format: json_object).",
                }),
            },
            "optional": {
                "connectivity": ("UNSLOTH_CONNECTIVITY", {
                    "tooltip": "Connect a Zs Unsloth Connectivity node to set the server URL and model.",
                }),
                "options": ("UNSLOTH_OPTIONS", {
                    "tooltip": "Connect a Zs Unsloth Options node to tune generation parameters.",
                }),
                "images": ("IMAGE", {
                    "tooltip": "Optional image(s) for vision-capable models. Sent as base64 image_url blocks.",
                }),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "UNSLOTH_META")
    RETURN_NAMES = ("result", "json_object", "meta")
    FUNCTION = "execute"
    CATEGORY = "Zs/Unsloth"

    def execute(self, system, prompt, format, connectivity=None, options=None, images=None):
        if connectivity is None:
            raise ValueError("[ZsUnslothGenerate] A Connectivity node is required.")

        url = connectivity["url"]
        model = connectivity["model"]
        if not model or not model.strip() or model.startswith("──"):
            raise ValueError("[ZsUnslothGenerate] No model selected — pick an actual model from the dropdown (not a section header).")
        chat_template = connectivity.get("chat_template", "")
        debug = (options or {}).get("debug", False)
        strip_thinking = (options or {}).get("strip_thinking", True)
        unload_after = (options or {}).get("unload_after_use", False)

        image_blocks = _images_to_content(images)
        user_content: list | str
        if image_blocks:
            user_content = [{"type": "text", "text": prompt}] + image_blocks
        else:
            user_content = prompt

        messages = []
        if system.strip():
            messages.append({"role": "system", "content": system.strip()})
        messages.append({"role": "user", "content": user_content})

        payload: dict = {"model": model, "messages": messages}
        _apply_options(payload, options)
        if format == "json":
            payload["response_format"] = {"type": "json_object"}

        if debug:
            import pprint
            safe = json.loads(json.dumps(payload))
            if image_blocks:
                for blk in safe["messages"][-1].get("content", []):
                    if blk.get("type") == "image_url":
                        blk["image_url"]["url"] = "[base64 truncated]"
            print(f"[ZsUnslothGenerate] POST {url}/v1/chat/completions")
            pprint.pprint(safe)

        headers, resp = _run_chat_completion(connectivity, payload, chat_template, timeout=180)

        data = resp.json()
        if debug:
            print(f"[ZsUnslothGenerate] Response:")
            print(json.dumps(data, indent=2))

        if resp.status_code != 200:
            err = data.get("error") or {}
            raise RuntimeError(f"[ZsUnslothGenerate] HTTP {resp.status_code}: {err.get('message', resp.text)}")

        text = _extract_text(data, "ZsUnslothGenerate", strip_thinking=strip_thinking)
        if unload_after:
            _unload_model(url, model, headers)
        meta = {"connectivity": connectivity, "options": options}
        return (text, json.dumps(data), meta)


# ---------------------------------------------------------------------------
# Node 4 — ZsUnslothChat (multi-turn with history)
# ---------------------------------------------------------------------------

class ZsUnslothChat:
    CATEGORY = "Zs/Unsloth"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "system": ("STRING", {
                    "multiline": True,
                    "default": "You are a helpful assistant.",
                    "tooltip": "System prompt. Updated in-place if the session already has one.",
                }),
                "prompt": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "tooltip": "User message for this turn.",
                }),
                "format": (["text", "json"], {
                    "tooltip": "'json' instructs the model to respond with valid JSON.",
                }),
            },
            "optional": {
                "connectivity": ("UNSLOTH_CONNECTIVITY", {
                    "tooltip": "Server URL and model selection.",
                }),
                "options": ("UNSLOTH_OPTIONS", {
                    "tooltip": "Generation parameter overrides.",
                }),
                "images": ("IMAGE", {
                    "tooltip": "Optional image(s) for this turn. Sent as base64 image_url blocks.",
                }),
                "history": ("UNSLOTH_HISTORY", {
                    "tooltip": "Connect the history output of a previous Chat node to continue the conversation.",
                }),
                "reset_session": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Clear all previous messages in this session and start fresh.",
                }),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("STRING", "STRING", "UNSLOTH_META", "UNSLOTH_HISTORY")
    RETURN_NAMES = ("result", "json_object", "meta", "history")
    FUNCTION = "execute"

    def execute(self, system, prompt, format, unique_id,
                connectivity=None, options=None, images=None,
                history=None, reset_session=False):
        if connectivity is None:
            raise ValueError("[ZsUnslothChat] A Connectivity node is required.")

        url = connectivity["url"]
        model = connectivity["model"]
        if not model or not model.strip() or model.startswith("──"):
            raise ValueError("[ZsUnslothChat] No model selected — pick an actual model from the dropdown (not a section header).")
        chat_template = connectivity.get("chat_template", "")
        debug = (options or {}).get("debug", False)
        strip_thinking = (options or {}).get("strip_thinking", True)
        unload_after = (options or {}).get("unload_after_use", False)

        session_key = history if history is not None else unique_id

        if reset_session:
            _CHAT_SESSIONS[session_key] = _ChatSession()
        if session_key not in _CHAT_SESSIONS:
            _CHAT_SESSIONS[session_key] = _ChatSession()

        session = _CHAT_SESSIONS[session_key]

        if system.strip():
            if session.messages and session.messages[0].get("role") == "system":
                session.messages[0] = {"role": "system", "content": system.strip()}
            else:
                session.messages.insert(0, {"role": "system", "content": system.strip()})

        image_blocks = _images_to_content(images)
        if image_blocks:
            user_content: list | str = [{"type": "text", "text": prompt}] + image_blocks
        else:
            user_content = prompt

        session.messages.append({"role": "user", "content": user_content})

        payload: dict = {
            "model": model,
            "messages": copy.deepcopy(session.messages),
        }
        _apply_options(payload, options)
        if format == "json":
            payload["response_format"] = {"type": "json_object"}

        if debug:
            import pprint
            safe = json.loads(json.dumps(payload))
            for msg in safe["messages"]:
                if isinstance(msg.get("content"), list):
                    for blk in msg["content"]:
                        if blk.get("type") == "image_url":
                            blk["image_url"]["url"] = "[base64 truncated]"
            print(f"[ZsUnslothChat] POST {url}/v1/chat/completions")
            pprint.pprint(safe)

        headers, resp = _run_chat_completion(connectivity, payload, chat_template, timeout=180)

        data = resp.json()
        if debug:
            print(f"[ZsUnslothChat] Response:")
            print(json.dumps(data, indent=2))

        if resp.status_code != 200:
            err = data.get("error") or {}
            raise RuntimeError(f"[ZsUnslothChat] HTTP {resp.status_code}: {err.get('message', resp.text)}")

        text = _extract_text(data, "ZsUnslothChat", strip_thinking=strip_thinking)
        session.messages.append({"role": "assistant", "content": text})
        if unload_after:
            _unload_model(url, model, headers)
        meta = {"connectivity": connectivity, "options": options}
        return (text, json.dumps(data), meta, session_key)


# ---------------------------------------------------------------------------
# Node 5 — ZsUnslothTools (server-side tool calling)
# ---------------------------------------------------------------------------

class ZsUnslothTools:
    CATEGORY = "Zs/Unsloth"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "system": ("STRING", {
                    "multiline": True,
                    "default": "You are a helpful assistant.",
                    "tooltip": "System prompt.",
                }),
                "prompt": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "tooltip": "User message sent to the model.",
                }),
                "enable_tools": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Activate Unsloth Studio's server-side tool execution. Requires the server to be running on localhost (tools are disabled by default when bound to 0.0.0.0).",
                }),
                "python": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Allow the model to execute Python code and return the output.",
                }),
                "web_search": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Allow the model to search the web and read page content.",
                }),
                "terminal": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Allow the model to run shell commands. Enable only when you fully trust the model's output.",
                }),
                "session_id": ("STRING", {
                    "default": "default",
                    "multiline": False,
                    "tooltip": "Shared context key for tool execution state. Reuse the same ID across chained calls to keep Python variables and search results in scope.",
                }),
            },
            "optional": {
                "connectivity": ("UNSLOTH_CONNECTIVITY", {
                    "tooltip": "Server URL and model selection.",
                }),
                "options": ("UNSLOTH_OPTIONS", {
                    "tooltip": "Generation parameter overrides.",
                }),
                "images": ("IMAGE", {
                    "tooltip": "Optional image(s) for vision-capable models.",
                }),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("result", "json_object")
    FUNCTION = "execute"

    def execute(self, system, prompt, enable_tools, python, web_search, terminal,
                session_id, connectivity=None, options=None, images=None):
        if connectivity is None:
            raise ValueError("[ZsUnslothTools] A Connectivity node is required.")

        url = connectivity["url"]
        model = connectivity["model"]
        if not model or not model.strip() or model.startswith("──"):
            raise ValueError("[ZsUnslothTools] No model selected — pick an actual model from the dropdown (not a section header).")
        chat_template = connectivity.get("chat_template", "")
        debug = (options or {}).get("debug", False)
        unload_after = (options or {}).get("unload_after_use", False)

        image_blocks = _images_to_content(images)
        if image_blocks:
            user_content: list | str = [{"type": "text", "text": prompt}] + image_blocks
        else:
            user_content = prompt

        messages = []
        if system.strip():
            messages.append({"role": "system", "content": system.strip()})
        messages.append({"role": "user", "content": user_content})

        payload: dict = {"model": model, "messages": messages}
        _apply_options(payload, options)

        if enable_tools:
            payload["enable_tools"] = True
            enabled: list[str] = []
            if python:
                enabled.append("python")
            if web_search:
                enabled.append("web_search")
            if terminal:
                enabled.append("terminal")
            if enabled:
                payload["enabled_tools"] = enabled
            if session_id.strip():
                payload["session_id"] = session_id.strip()

        if debug:
            import pprint
            safe = json.loads(json.dumps(payload))
            if image_blocks:
                for blk in safe["messages"][-1].get("content", []):
                    if blk.get("type") == "image_url":
                        blk["image_url"]["url"] = "[base64 truncated]"
            print(f"[ZsUnslothTools] POST {url}/v1/chat/completions")
            pprint.pprint(safe)

        headers, resp = _run_chat_completion(connectivity, payload, chat_template, timeout=300)

        data = resp.json()
        if debug:
            print(f"[ZsUnslothTools] Response:")
            print(json.dumps(data, indent=2))

        if resp.status_code != 200:
            err = data.get("error") or {}
            raise RuntimeError(f"[ZsUnslothTools] HTTP {resp.status_code}: {err.get('message', resp.text)}")

        text = _extract_text(data, "ZsUnslothTools")
        if unload_after:
            _unload_model(url, model, headers)
        return (text, json.dumps(data))


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

NODE_CLASS_MAPPINGS = {
    "ZsUnslothConnectivity": ZsUnslothConnectivity,
    "ZsUnslothOptions":      ZsUnslothOptions,
    "ZsUnslothGenerate":     ZsUnslothGenerate,
    "ZsUnslothChat":         ZsUnslothChat,
    "ZsUnslothTools":        ZsUnslothTools,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ZsUnslothConnectivity": "Zs Unsloth Connectivity",
    "ZsUnslothOptions":      "Zs Unsloth Options",
    "ZsUnslothGenerate":     "Zs Unsloth Generate",
    "ZsUnslothChat":         "Zs Unsloth Chat",
    "ZsUnslothTools":        "Zs Unsloth Tools",
}
