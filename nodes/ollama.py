from __future__ import annotations
import copy
import random
import re

from ollama import Client
import numpy as np
import base64
from io import BytesIO
from server import PromptServer
from aiohttp import web
from pprint import pprint
from PIL import Image
from PIL.PngImagePlugin import PngInfo
import os
from typing import TYPE_CHECKING, Any, Literal
from dataclasses import dataclass, field
from pydantic.json_schema import JsonSchemaValue

if TYPE_CHECKING:
    import torch


@dataclass
class ChatSession:
    messages: list[dict] = field(default_factory=list)
    model: str = ""


CHAT_SESSIONS: dict[str, ChatSession] = {}


def _filter_enabled_options(options: dict[str, Any] | None) -> dict[str, Any] | None:
    if not options:
        return None
    enablers = [
        "enable_mirostat", "enable_mirostat_eta", "enable_mirostat_tau",
        "enable_num_ctx", "enable_repeat_last_n", "enable_repeat_penalty",
        "enable_temperature", "enable_seed", "enable_stop", "enable_tfs_z",
        "enable_num_predict", "enable_top_k", "enable_top_p", "enable_min_p",
    ]
    out: dict[str, Any] = {}
    for enabler in enablers:
        if options.get(enabler, False):
            key = enabler.replace("enable_", "")
            out[key] = options[key]
    return out or None


def _flatten_alpha(img: Image.Image) -> Image.Image:
    """Composite RGBA onto white so masked areas are opaque white, not transparent."""
    if img.mode == 'RGBA':
        bg = Image.new('RGBA', img.size, (255, 255, 255, 255))
        bg.paste(img, mask=img.split()[3])
        return bg.convert('RGB')
    return img


@PromptServer.instance.routes.post("/zs_ollama/get_models")
async def zs_get_models_endpoint(request):
    data = await request.json()
    url = data.get("url")
    client = Client(host=url)
    models = client.list().get('models', [])
    try:
        models = [model['model'] for model in models]
        return web.json_response(models)
    except Exception:
        models = [model['name'] for model in models]
        return web.json_response(models)


class ZsOllamaOptions:
    @classmethod
    def INPUT_TYPES(s):
        seed = random.randint(1, 2 ** 31)
        return {
            "required": {
                "enable_mirostat": ("BOOLEAN", {"default": False}),
                "mirostat": ("INT", {"default": 0, "min": 0, "max": 2, "step": 1}),
                "enable_mirostat_eta": ("BOOLEAN", {"default": False}),
                "mirostat_eta": ("FLOAT", {"default": 0.1, "min": 0, "step": 0.1}),
                "enable_mirostat_tau": ("BOOLEAN", {"default": False}),
                "mirostat_tau": ("FLOAT", {"default": 5.0, "min": 0, "step": 0.1}),
                "enable_num_ctx": ("BOOLEAN", {"default": False}),
                "num_ctx": ("INT", {"default": 2048, "min": 0, "max": 2 ** 31, "step": 1}),
                "enable_repeat_last_n": ("BOOLEAN", {"default": False}),
                "repeat_last_n": ("INT", {"default": 64, "min": -1, "max": 64, "step": 1}),
                "enable_repeat_penalty": ("BOOLEAN", {"default": False}),
                "repeat_penalty": ("FLOAT", {"default": 1.1, "min": 0, "max": 2, "step": 0.05}),
                "enable_temperature": ("BOOLEAN", {"default": False}),
                "temperature": ("FLOAT", {"default": 0.8, "min": -10, "max": 10, "step": 0.05}),
                "enable_seed": ("BOOLEAN", {"default": False}),
                "seed": ("INT", {"default": seed, "min": 0, "max": 2 ** 31, "step": 1}),
                "enable_stop": ("BOOLEAN", {"default": False}),
                "stop": ("STRING", {"default": "", "multiline": False}),
                "enable_tfs_z": ("BOOLEAN", {"default": False}),
                "tfs_z": ("FLOAT", {"default": 1, "min": 1, "max": 1000, "step": 0.05}),
                "enable_num_predict": ("BOOLEAN", {"default": False}),
                "num_predict": ("INT", {"default": -1, "min": -2, "max": 2048, "step": 1}),
                "enable_top_k": ("BOOLEAN", {"default": False}),
                "top_k": ("INT", {"default": 40, "min": 0, "max": 100, "step": 1}),
                "enable_top_p": ("BOOLEAN", {"default": False}),
                "top_p": ("FLOAT", {"default": 0.9, "min": 0, "max": 1, "step": 0.05}),
                "enable_min_p": ("BOOLEAN", {"default": False}),
                "min_p": ("FLOAT", {"default": 0.0, "min": 0, "max": 1, "step": 0.05}),
                "debug": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("OLLAMA_OPTIONS",)
    RETURN_NAMES = ("options",)
    FUNCTION = "ollama_options"
    CATEGORY = "Zs/Ollama"

    def ollama_options(self, **kargs):
        if kargs['debug']:
            pprint(kargs)
        return (kargs,)


class ZsOllamaConnectivity:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "url": ("STRING", {"multiline": False, "default": "http://127.0.0.1:11434"}),
                "model": ((), {}),
                "keep_alive": ("INT", {"default": 5, "min": -1, "max": 120, "step": 1}),
                "keep_alive_unit": (["minutes", "hours"],),
            },
        }

    RETURN_TYPES = ("OLLAMA_CONNECTIVITY",)
    RETURN_NAMES = ("connection",)
    FUNCTION = "ollama_connectivity"
    CATEGORY = "Zs/Ollama"

    def ollama_connectivity(self, url, model, keep_alive, keep_alive_unit):
        return ({"url": url, "model": model, "keep_alive": keep_alive, "keep_alive_unit": keep_alive_unit},)


class ZsOllamaGenerate:
    def __init__(self):
        self.saved_context = None

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "system": ("STRING", {"multiline": True, "default": "You are a helpful assistant."}),
                "prompt": ("STRING", {"multiline": True, "default": "Describe this image."}),
                "think": ("BOOLEAN", {"default": False}),
                "keep_context": ("BOOLEAN", {"default": False}),
                "format": (["text", "json"],),
            },
            "optional": {
                "connectivity": ("OLLAMA_CONNECTIVITY", {"forceInput": False}),
                "options": ("OLLAMA_OPTIONS", {"forceInput": False}),
                "images": ("IMAGE", {"forceInput": False}),
                "context": ("OLLAMA_CONTEXT", {"forceInput": False}),
                "meta": ("OLLAMA_META", {"forceInput": False}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "OLLAMA_CONTEXT", "OLLAMA_META",)
    RETURN_NAMES = ("result", "thinking", "context", "meta",)
    FUNCTION = "generate"
    CATEGORY = "Zs/Ollama"
    DESCRIPTION = "Ollama Generate with alpha-channel fix: transparent/masked areas are composited onto white before sending to the vision model."

    def get_request_options(self, options):
        if options is None:
            return None
        response = {}
        enablers = [
            'enable_mirostat', 'enable_mirostat_eta', 'enable_mirostat_tau',
            'enable_num_ctx', 'enable_repeat_last_n', 'enable_repeat_penalty',
            'enable_temperature', 'enable_seed', 'enable_stop', 'enable_tfs_z',
            'enable_num_predict', 'enable_top_k', 'enable_top_p', 'enable_min_p',
        ]
        for enabler in enablers:
            if options.get(enabler):
                key = enabler.replace("enable_", "")
                response[key] = options[key]
        return response or None

    def generate(self, system, prompt, think, keep_context, format, context=None, options=None, connectivity=None, images=None, meta=None):
        if connectivity is None and meta is None:
            raise Exception("Required input: connectivity or meta.")
        if connectivity is None and meta.get('connectivity') is None:
            raise Exception("Required input: connectivity or connectivity in meta.")

        if meta is not None:
            if connectivity is not None:
                meta["connectivity"] = connectivity
            if options is not None:
                meta["options"] = options
        else:
            meta = {"options": options, "connectivity": connectivity}

        url = meta['connectivity']['url']
        model = meta['connectivity']['model']
        client = Client(host=url)
        debug_print = meta.get('options') is not None and meta['options'].get('debug', False)

        if format == "text":
            format = ''

        if context is not None and isinstance(context, str):
            context = [int(x.strip()) for x in context.split(',')]

        if keep_context and context is None:
            context = self.saved_context

        keep_alive_unit = 'm' if meta['connectivity']['keep_alive_unit'] == "minutes" else 'h'
        request_keep_alive = str(meta['connectivity']['keep_alive']) + keep_alive_unit
        request_options = self.get_request_options(options)

        images_b64 = None
        if images is not None:
            images_b64 = []
            for image in images:
                i = 255. * image.cpu().numpy()
                img = Image.fromarray(np.clip(i, 0, 255).astype(np.uint8))
                img = _flatten_alpha(img)
                buffered = BytesIO()
                img.save(buffered, format="PNG")
                images_b64.append(str(base64.b64encode(buffered.getvalue()), 'utf-8'))

        response = client.generate(
            model=model,
            system=system,
            prompt=prompt,
            images=images_b64,
            context=context,
            think=think,
            options=request_options,
            keep_alive=request_keep_alive,
            format=format,
        )

        ollama_response_text = response['response']
        ollama_response_thinking = response['thinking'] if think else None

        if keep_context:
            self.saved_context = response["context"]

        return ollama_response_text, ollama_response_thinking, response['context'], meta,


class ZsOllamaChat:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "system": ("STRING", {"multiline": True, "default": "You are a helpful assistant."}),
                "prompt": ("STRING", {"multiline": True, "default": "Describe this image."}),
                "think": ("BOOLEAN", {"default": False}),
                "format": (["text", "json"],),
            },
            "optional": {
                "connectivity": ("OLLAMA_CONNECTIVITY", {"forceInput": False}),
                "options": ("OLLAMA_OPTIONS", {"forceInput": False}),
                "images": ("IMAGE", {"forceInput": False}),
                "meta": ("OLLAMA_META", {"forceInput": False}),
                "history": ("OLLAMA_HISTORY", {"forceInput": False}),
                "reset_session": ("BOOLEAN", {"default": False}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("STRING", "STRING", "OLLAMA_META", "OLLAMA_HISTORY",)
    RETURN_NAMES = ("result", "thinking", "meta", "history",)
    FUNCTION = "chat"
    CATEGORY = "Zs/Ollama"
    DESCRIPTION = "Ollama Chat with alpha-channel fix: transparent/masked areas are composited onto white before sending to the vision model."

    def chat(self, system, prompt, think, unique_id, format, options=None, connectivity=None, images=None, meta=None, history=None, reset_session=False):
        if meta is None:
            if connectivity is None:
                raise ValueError("Either 'connectivity' or 'meta' must be provided.")
            meta = {}

        if connectivity is not None:
            meta["connectivity"] = connectivity
        if options is not None:
            meta["options"] = options
        else:
            meta["options"] = None

        if "connectivity" not in meta or meta["connectivity"] is None:
            raise ValueError("'connectivity' must be present in meta.")

        url = meta["connectivity"]["url"]
        model = meta["connectivity"]["model"]
        client = Client(host=url)

        ollama_format: Literal["", "json"] | JsonSchemaValue | None = "json" if format == "json" else ""

        keep_alive_unit = "m" if meta["connectivity"]["keep_alive_unit"] == "minutes" else "h"
        request_keep_alive = str(meta["connectivity"]["keep_alive"]) + keep_alive_unit
        request_options = _filter_enabled_options(options)

        images_b64: list[str] | None = None
        if images is not None:
            images_b64 = []
            for image in images:
                i = 255.0 * image.cpu().numpy()
                img = Image.fromarray(np.clip(i, 0, 255).astype(np.uint8))
                img = _flatten_alpha(img)
                buffered = BytesIO()
                img.save(buffered, format="PNG")
                images_b64.append(base64.b64encode(buffered.getvalue()).decode("utf-8"))

        session_key = history if history is not None else unique_id

        if reset_session:
            CHAT_SESSIONS[session_key] = ChatSession()

        if session_key not in CHAT_SESSIONS:
            CHAT_SESSIONS[session_key] = ChatSession()

        session = CHAT_SESSIONS[session_key]
        history = session_key

        if system:
            if session.messages and session.messages[0].get("role") == "system":
                session.messages[0] = {"role": "system", "content": system}
            else:
                session.messages.insert(0, {"role": "system", "content": system})

        session.messages.append({"role": "user", "content": prompt})

        messages_for_api = copy.deepcopy(session.messages)
        if images_b64 is not None:
            messages_for_api[-1]["images"] = images_b64

        response = client.chat(
            model=model,
            messages=messages_for_api,
            options=request_options,
            keep_alive=request_keep_alive,
            format=ollama_format,
        )

        ollama_response_text = response.message.content
        ollama_response_thinking = response.message.thinking if think else None

        session.messages.append({"role": "assistant", "content": ollama_response_text})

        return ollama_response_text, ollama_response_thinking, meta, history,


NODE_CLASS_MAPPINGS = {
    "ZsOllamaOptions": ZsOllamaOptions,
    "ZsOllamaConnectivity": ZsOllamaConnectivity,
    "ZsOllamaGenerate": ZsOllamaGenerate,
    "ZsOllamaChat": ZsOllamaChat,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ZsOllamaOptions": "Zs Ollama Options",
    "ZsOllamaConnectivity": "Zs Ollama Connectivity",
    "ZsOllamaGenerate": "Zs Ollama Generate",
    "ZsOllamaChat": "Zs Ollama Chat",
}
