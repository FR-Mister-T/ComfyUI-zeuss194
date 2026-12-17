# ComfyUI-zeuss194

A personal set of ComfyUI custom nodes built with the **V3 node API** (`comfy_api.latest.io`).

---

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/FR-Mister-T/ComfyUI-zeuss194.git
```

Restart ComfyUI. All nodes appear under the **zeuss194/** category in the Add Node menu.

---

## Nodes

### PromptConcat (ZS)
**Category:** `zeuss194/Prompt`

Concatenates two prompt strings with a configurable separator.

| Input | Type | Description |
|-------|------|-------------|
| `prompt1` | STRING (optional) | First prompt string |
| `prompt2` | STRING (optional) | Second prompt string |
| `separator` | STRING (optional) | Text inserted between the two prompts. Supports `\n` escape for newlines. |

| Output | Type | Description |
|--------|------|-------------|
| `prompt` | STRING | `prompt1 + separator + prompt2` |

**Use case:** Chain partial prompts from different nodes (e.g. a system prompt loaded from file + a dynamic user prompt) without a text editor node.

---

### Load Text (ZS)
**Category:** `zeuss194/Text`

Load the content of a `.txt` file, with a live in-node preview, an optional edit mode, and an optional file creation mode.

#### File selection

Three ways to point at a file, evaluated in priority order:

1. **`file_path`** — paste any absolute path directly. Takes priority over the dropdowns.
2. **`root_dir` + `file`** — pick a pre-configured directory and then a file inside it. Directory list is read from the pysssss `text_file_dirs.json` config if present, otherwise falls back to ComfyUI `input/` and `output/`.
3. The file combo updates dynamically when `root_dir` changes (no workflow run needed).

#### Preview
A read-only text area inside the node shows the file content immediately when a path or file is selected — before running the workflow.

#### Edit mode (`enable_edit` toggle)
- When turned **ON**: an editable text area appears pre-filled with the loaded file content.
- The user can freely modify the text.
- On workflow execution the edited content is sent to the `text_edit` output. The original `text` output always reflects the file on disk unchanged.

#### Create mode (`enable_create` toggle)
- When turned **ON**: a filename input, a content text area, and a **💾 Save New File** button appear.
- Clicking Save writes a new `.txt` file directly into the selected `root_dir` (no workflow run needed).
- `.txt` extension is appended automatically if omitted.
- The file combo refreshes immediately after a successful save.

| Output | Type | Description |
|--------|------|-------------|
| `text` | STRING | Raw content of the file on disk |
| `text_edit` | STRING | Edited content when Edit mode is ON; mirrors `text` otherwise |

**Use case:** Load system prompts for LLM/captioning nodes. The edit mode lets you tweak the prompt on the fly without touching the file.

---

### Load Image from Folder (ZS)
**Category:** `zeuss194/Image`

Browse a folder of images via an interactive thumbnail gallery inside the node, select one or more images, and output them.

#### Gallery widget
- Thumbnails are rendered directly on the node canvas and update without running the workflow.
- Resize the node to get more rows and columns — the grid adapts dynamically.
- Thumbnails are loaded lazily and cached for the session.

#### Header buttons

| Button | Action |
|--------|--------|
| **☑ Page** | Select / deselect all images on the current page |
| **☑ All** | Select / deselect every image in the folder |
| **◄ / ►** | Navigate pages |
| **✕ Reset** | Clear the entire selection |
| **🔄 Reload** | Rescan the folder, refresh thumbnails, and reset the selection |

#### Output modes

| Mode | Gallery selection | Output per run |
|------|------------------|----------------|
| **single** | Click replaces (one image at a time) | The selected image |
| **series** | Click toggles (multi-select) | `selected[index % N]` — set index control to **increment** and queue N times to process each image once |
| **batch** | Click toggles (multi-select) | All selected images stacked into one tensor `[N, H, W, C]` |

**`index`** — used in `single` and `series` modes. Set *control after generate* to **increment** to cycle through selected images across multiple queued runs.

Images with different resolutions are automatically resized to match the first selected image.

| Input | Type | Description |
|-------|------|-------------|
| `folder_path` | STRING | Absolute path to the image folder. Leave blank to use the ComfyUI input directory. |
| `mode` | COMBO | `single` / `series` / `batch` |
| `index` | INT | Cycling index for single/series mode |

| Output | Type | Description |
|--------|------|-------------|
| `image` | IMAGE | Selected image(s) as a tensor batch |
| `mask` | MASK | Alpha channel mask(s) |
| `count` | INT | Number of selected images |

**Use case:** Pick a specific subset of images from a large folder for captioning or training data processing. Use **series** mode to caption each image individually in separate workflow runs.

---

### Save Image (ZS)
**Category:** `zeuss194/Image`

Save images to disk with optional per-image caption sidecar files. Forked from KJNodes `SaveImageKJ` with a fix for batch caption lists.

| Input | Type | Description |
|-------|------|-------------|
| `images` | IMAGE | Batch of images to save |
| `filename_prefix` | STRING | Filename prefix. Supports ComfyUI tokens like `%date:yyyy-MM-dd%`. |
| `output_folder` | STRING | Absolute path or subfolder name inside the ComfyUI output directory. Created automatically if it doesn't exist. |
| `caption` | STRING (optional) | Caption text to write alongside each image. Accepts a **single string** (same caption for all images) or a **list** (one caption per image in the batch — output from WD14 tagger and similar nodes). |
| `caption_file_extension` | STRING (optional) | Extension for the caption sidecar file. Default: `.txt` |

| Output | Type | Description |
|--------|------|-------------|
| `filename` | STRING | Path to the last saved file |

**Use case:** Save captioned images for LoRA training datasets. Connect the output of an image tagger (WD14, Florence, etc.) directly to `caption` — batch lists are handled correctly, writing one `.txt` file per image.

---

---

## Ollama nodes

Five nodes that connect ComfyUI to a running [Ollama](https://ollama.com) server.  
All nodes live under **Zs/Ollama** in the Add Node menu.

### Quick-start

1. Install and start Ollama (`ollama serve`).
2. Pull a model (`ollama pull llama3.2`).
3. Drop a **Zs Ollama Connectivity** node, set the URL (default `http://127.0.0.1:11434`), click **🔄 Reconnect** — the model dropdown populates automatically.
4. Wire it into **Zs Ollama Generate** or **Zs Ollama Chat**, add a prompt, queue.

---

### Zs Ollama Connectivity
**Output:** `OLLAMA_CONNECTIVITY`

| Input | Default | Description |
|-------|---------|-------------|
| `url` | `http://127.0.0.1:11434` | Base URL of your Ollama server |
| `model` | *(dropdown)* | Model to use. Click **🔄 Reconnect** to refresh the list from the server. |
| `api_key` | *(blank)* | Bearer token for remote Ollama instances with auth. Leave blank for local use. |

The **🔄 Reconnect** button refreshes the model list live. The dropdown updates automatically whenever `url` or `api_key` changes.

---

### Zs Ollama Options
**Output:** `OLLAMA_OPTIONS`

Optional parameter overrides. Each parameter has an `enable_` toggle — only enabled values are sent to the API.

| Parameter | Default | Range | Description |
|-----------|---------|-------|-------------|
| `temperature` | 0.8 | 0–2 | Randomness. Higher = more creative. |
| `top_p` | 0.9 | 0–1 | Nucleus sampling threshold. |
| `top_k` | 40 | 0–200 | Limit vocabulary to top-k tokens per step. |
| `repeat_penalty` | 1.1 | 1–2 | Penalise recently used tokens. 1.0 = off. |
| `num_predict` | 2048 | 1–32768 | Maximum tokens to generate. |
| `seed` | random | 0–2³¹ | Fixed seed for reproducible outputs. |
| `debug` | False | — | Print full request and response to the console. |

---

### Zs Ollama Generate
Single-shot text generation (no history).

| Input | Type | Description |
|-------|------|-------------|
| `system` | STRING | System prompt. |
| `prompt` | STRING | User message. |
| `format` | `text` / `json` | `json` forces a valid JSON response. |
| `connectivity` | OLLAMA_CONNECTIVITY | Server + model. |
| `options` | OLLAMA_OPTIONS | Parameter overrides (optional). |
| `images` | IMAGE | Vision input for multimodal models (optional). |

| Output | Description |
|--------|-------------|
| `result` | Model's text response. |
| `json_object` | Raw JSON response from the API. |

---

### Zs Ollama Chat
Multi-turn conversation with persistent in-memory history.

Same inputs as Generate, plus:

| Input | Default | Description |
|-------|---------|-------------|
| `history` | *(optional)* | Connect the `history` output of a previous Chat node to continue the conversation. |
| `reset_session` | False | Clear the conversation history and start fresh. |

| Output | Description |
|--------|-------------|
| `result` | Model's reply for this turn. |
| `json_object` | Raw API response. |
| `history` | Session key — feed back into `history` input to continue the conversation. |

**Tip:** Loop the `history` output back to `history` input to build a multi-turn conversation across multiple queue runs.

---

---

## Unsloth Studio nodes

Five nodes that connect ComfyUI to a running [Unsloth Studio](https://unsloth.ai) server. Unsloth Studio gives access to GGUF and safetensors LLMs not in the official Ollama library, including vision-language models.  
All nodes live under **Zs/Unsloth** in the Add Node menu.

### Prerequisites

- Unsloth Studio installed and running (`unsloth-studio` in your terminal).
- Default address: `http://127.0.0.1:8888`.
- You need either your Studio **web UI password** or an **API key** (generated in Studio → Settings → API Keys, format `sk-unsloth-…`).

---

### Quick-start

1. Start Unsloth Studio.
2. Drop a **Zs Unsloth Connectivity** node, set the URL, enter your password or API key.
3. Click **🔄 Reconnect** — the model dropdown shows four sections (see below).
4. Select a model. Wire Connectivity into **Zs Unsloth Generate**, add a prompt, queue.
5. On the first run the node auto-loads the model into VRAM (can take seconds to minutes depending on model size).

---

### Zs Unsloth Connectivity
**Output:** `UNSLOTH_CONNECTIVITY`

| Input | Default | Description |
|-------|---------|-------------|
| `url` | `http://127.0.0.1:8888` | Base URL of your Unsloth Studio server. If you copied the URL from the Studio startup log (e.g. `http://127.0.0.1:8888/api`), the trailing `/api` is stripped automatically. |
| `model` | *(dropdown)* | Model to use. Click **🔄 Reconnect** to refresh. |
| `password` | *(blank)* | Unsloth Studio web UI password. Used to obtain a Bearer token automatically. |
| `api_key` | *(blank)* | API key from Studio → Settings → API Keys (`sk-unsloth-…`). Takes priority over password if both are set. |
| `chat_template` | *(blank)* | Optional Jinja2 chat template override applied at model load time. Leave blank to use the model's built-in template. Changing this triggers a model reload. |

#### Model dropdown sections

| Section | What it contains | Notes |
|---------|-----------------|-------|
| `── Local (on disk) ──` | Absolute paths to model directories or GGUF files found on disk | Loads directly from disk, **no network activity**. Prefer these. |
| `── Hub (downloadable) ──` | Unsloth's curated list of ~40 recommended GGUF models | Downloaded automatically on first use. |
| `── HF cache (may include non-LLM models) ──` | Everything in your HuggingFace cache | Includes ComfyUI utility models (CLIP, aesthetic scorers, etc.) that Unsloth cannot run — will fail gracefully if selected. |
| `── Ollama links ⚠ may not work ──` | Models pulled via Ollama and symlinked as GGUFs | Ollama uses non-standard GGUF packaging that can make llama.cpp refuse to load them. Use only as a last resort. |

**Deduplication:** if a model appears both as a local path and as an HF repo ID, the local path entry wins and the HF ID is removed from the list — this prevents Unsloth from triggering a redundant download.

---

### Zs Unsloth Options
**Output:** `UNSLOTH_OPTIONS`

| Parameter | Default | Description |
|-----------|---------|-------------|
| `enable_temperature` + `temperature` | off / 0.6 | Sampling temperature. 0.6 is Unsloth's recommended baseline. |
| `enable_top_p` + `top_p` | off / 0.95 | Nucleus sampling. |
| `enable_top_k` + `top_k` | off / 20 | Top-k vocabulary limit. |
| `enable_min_p` + `min_p` | off / 0.05 | Minimum token probability relative to the top token. Unsloth-specific. |
| `enable_repeat_penalty` + `repeat_penalty` | off / 1.1 | Repetition penalty. 1.0 = disabled. |
| `enable_max_tokens` + `max_tokens` | off / 2048 | Maximum tokens to generate. |
| `enable_seed` + `seed` | off / random | Fixed seed for reproducible outputs. |
| `debug` | False | Print full request payload and raw API response to the ComfyUI console. |
| `unload_after_use` | False | **Unload the model from VRAM immediately after generation.** The next run reloads automatically. Use this in workflows where diffusion nodes run after the LLM step and need the full VRAM budget. |
| `strip_thinking` | True | Remove `<think>…</think>` reasoning blocks from the output so only the final answer is returned. Disable to see the full chain of thought. |
| `thinking_mode` | `default` | `default` — model decides. `enabled` — force reasoning on (`enable_thinking=true`). `disabled` — suppress chain-of-thought. Only affects models that support thinking (QwQ, DeepSeek-R1, Qwen3, etc.). |
| `reasoning_effort` | `default` | Reasoning budget: `none / low / medium / high / max`. Supported by models with effort-level templates. `default` sends nothing. |

---

### Zs Unsloth Generate
Single-shot completion — sends one system + user message, returns one response. No conversation history.

| Input | Type | Description |
|-------|------|-------------|
| `system` | STRING | System prompt (sets the model's role). |
| `prompt` | STRING | User message. |
| `format` | `text` / `json` | `json` instructs the model to reply with valid JSON. |
| `connectivity` | UNSLOTH_CONNECTIVITY | Server, model, and auth. Required. |
| `options` | UNSLOTH_OPTIONS | Parameter overrides (optional). |
| `images` | IMAGE | Vision input for multimodal models (optional). Sent as base64 image_url blocks. |

| Output | Description |
|--------|-------------|
| `result` | Model's text response (thinking blocks stripped by default). |
| `json_object` | Full raw JSON response from the API. |
| `meta` | Internal metadata (connectivity + options) for debugging. |

**Model auto-load:** on every run the node calls `POST /api/inference/load` first. If the model is already loaded it returns in <1 s. If it needs to load (or download), the node waits up to 10 minutes.

---

### Zs Unsloth Chat
Multi-turn conversation with persistent in-memory history. Same inputs as Generate, plus:

| Input | Default | Description |
|-------|---------|-------------|
| `history` | *(optional)* | Connect the `history` output of a previous Chat node to continue the same conversation. |
| `reset_session` | False | Wipe the conversation history and start a new session. |

| Output | Description |
|--------|-------------|
| `result` | Model's reply for this turn. |
| `json_object` | Raw API response. |
| `meta` | Metadata. |
| `history` | Session key — loop back to `history` input for the next turn. |

---

### Zs Unsloth Tools
Like Generate but activates Unsloth Studio's **server-side tool execution**. The model can run Python, search the web, and read results before composing its response.

> **Requirement:** Unsloth Studio must be running on `localhost`. Tools are disabled when the server is bound to `0.0.0.0`.

| Input | Default | Description |
|-------|---------|-------------|
| `system` / `prompt` / `format` | — | Same as Generate. |
| `enable_tools` | True | Master switch for tool execution. |
| `python` | True | Let the model run Python code and return the output. |
| `web_search` | True | Let the model search the web and read page content. |
| `terminal` | False | Let the model run shell commands. **Enable only when you fully trust the model's output.** |
| `session_id` | `default` | Shared context key for tool state. Reuse the same ID across chained calls to keep Python variables and search results in scope. |
| `connectivity` | — | Required. |
| `options` | — | Optional parameter overrides. |
| `images` | — | Optional vision input. |

| Output | Description |
|--------|-------------|
| `result` | Final text response (after any tool calls). |
| `json_object` | Full response including tool call/result blocks. |

---

### Auth reference

| Scenario | What to fill in |
|----------|----------------|
| Local Studio, no auth configured | Leave both `password` and `api_key` blank. |
| Studio with web UI password | Enter the password in `password`. A JWT token is obtained automatically and cached for ~23 hours. |
| Studio with API key | Generate a key in Studio → Settings → API Keys, paste it in `api_key`. Takes priority over password. |
| Remote Studio | Set `url` to the remote address, use `api_key` for auth. |

---

### Troubleshooting

| Error | Cause | Fix |
|-------|-------|-----|
| `Value not in list: model '…' not in ['']` | Saved workflow loaded before JS fetched the model list. | Fixed automatically — just queue the workflow, it will validate correctly. |
| `Authentication failed` | Wrong password or expired API key. | Re-enter credentials and click **🔄 Reconnect**. |
| `No model loaded. Call POST /inference/load first.` | Old Unsloth Studio version or model load failed silently. | Should never appear with current nodes — auto-load is called before every generation. If it does, check Unsloth Studio logs. |
| `Failed to load model: This model is not supported yet.` | Model architecture not supported by Unsloth (common for non-GGUF models). | Use a GGUF version of the model from HuggingFace instead of a safetensors HF repo ID. |
| `Some Ollama models do not work with llama.cpp.` | Ollama's GGUF blob uses non-standard packaging. | Download the GGUF directly from HuggingFace rather than pulling it via `ollama pull`. |
| `Timeout waiting for 'loaded' response (no activity for 300s)` | Unsloth Studio's internal orchestrator IPC timeout. Happens with large safetensors models that don't send heartbeats while loading. | The node now checks if the model actually loaded and proceeds if it did. If not, load the model from the Unsloth Studio web UI first, then re-run the node — it will detect `already_loaded` instantly. |
| Output contains `<think>…</think>` blocks | Model is a reasoning model outputting its chain of thought. | Enable `strip_thinking` in Options (on by default). |
| VRAM not freed after generation | Model stays loaded by default for fast re-use. | Enable `unload_after_use` in Options. |

## DFloat11 nodes (ROCm)

[DFloat11](https://github.com/LeanModels/DFloat11) compresses BF16 weights **losslessly** to about 70% of their size. It Huffman-codes the 8 exponent bits and keeps the sign and mantissa as they are. Weights are decoded on the GPU one transformer block at a time, just before that block runs, so outputs are **bit-identical** to the BF16 model.

These nodes are a self-contained ROCm implementation. They need no cupy, no pip `dfloat11` and no CUDA. The decode kernel (`kernel/decode_hip.cu`, from [VX1D/DFloat11-ROCM](https://github.com/VX1D/DFloat11-ROCM), Apache-2.0) is compiled at runtime with HIPRTC for the GPU's `gfx` arch. It is cached in `nodes/dfloat11/.cache/` and launched through the same `libamdhip64` that PyTorch uses.

### DFloat11 Loader (ZS, ROCm)

| Input | Description |
|-------|-------------|
| `model_name` | A DF11 `.safetensors` file in `models/diffusion_models`. Only DF11 files are listed (detected from the header). |
| `decode_ahead` | Decodes the next block on a second HIP stream while the current one computes. Costs one extra block-sized BF16 buffer (416 MB on Qwen 2.1). It measured no gain on the 7600 XT, so it is **off** by default. |

Output: `MODEL`, usable like any `UNETLoader` output.

- **Formats:**
  - ComfyUI-native DF11 files, for example those at [huggingface.co/mingyi456](https://huggingface.co/mingyi456): Qwen-Image 2.1, Fibo 2.0 and Anima. Krea 2 is detected but does not fit in 16 GB.
  - Files made by the compressor below. These carry their exact layout in `__metadata__`, so any architecture ComfyUI can detect will load.
- **LoRA:** standard `LoraLoader` / `LoraLoaderModelOnly` / LoRA stacks work. Each LoRA is merged into the freshly decoded weight on every step. `lora_mode` picks how:
  - `fast` (default): an in-place replay of ComfyUI's own LoRA math, so output is **bit-identical** to BF16+LoRA.
  - `fastest`: one fused `addmm` per layer (fp32 accumulate, single rounding). Same quality, but not bit-identical.
  - `exact`: ComfyUI's generic per-forward patch path. DoRA, LoKr, LoHa and LoCon always use it.
- **Not supported:** hooked or scheduled LoRAs (`Create Hook LoRA` and similar). DF11 weights never sit in memory as plain tensors.
- **Memory:** the whole compressed model is kept in VRAM, plus one or two decode buffers the size of the largest block. When ComfyUI needs room, the model is unloaded entirely; there is no partial offload.

### DFloat11 Compress (ZS)

Compresses a BF16 model in `models/diffusion_models` into `<name>-DF11.safetensors` next to it.
- Encoding is CPU-only and runs in a subprocess with `workers` parallel processes (vectorised NumPy, about 15 M params/s per worker).
- `verify` decodes every block on the GPU and checks it bit-for-bit against the source. ComfyUI's loaded models are unloaded first.

The same tool runs standalone, which is the better choice for big models because it runs outside ComfyUI's memory cgroup:

```bash
venv_py313/bin/python custom_nodes/ComfyUI-zeuss194/nodes/dfloat11/tools/df11_compress.py \
    models/diffusion_models/anima-base-v1.0.safetensors --workers 6 --verify
```

Anima 2B: 4.18 GB → 2.89 GB in 103 s (6 workers, 10.7 GB peak RAM), 36/36 blocks bit-exact.

### Measured on RX 7600 XT (gfx1102)

| | BF16 | DF11 |
|---|---|---|
| Anima forward (768 px latent) | 516 ms, 4.32 GiB peak | 554 ms, 3.23 GiB peak, output bit-identical |
| Anima 1024², cfg 4, 20 steps (KSampler, dynamic VRAM) | 51.3 s | 52.3 s |
| … + LoRA (Character Sheet) | 51.3 s | `fast` 53.7 s (bit-identical) · `fastest` 53.4 s · `exact` 54.2 s |
| Qwen-Image 2.1, 1024², cfg 1, 10 steps (vs `qwen_image_2.1_int8_convrot`) | int8: 2.45 s/it, 7.3 GB | DF11: 2.73 s/it (+12%), 10.1 GB loaded incl. buffers, 11.6 GiB whole-GPU peak; lossless BF16 instead of int8 |
| Decode throughput | – | ~95 GB/s of BF16 output (4.5 ms per Qwen-Image 2.1 block) |

## Qwen Image 2.1 Reference Strength (ZS)

Raises or lowers how much the generated image attends to one reference image in Qwen Image 2.1 edits. Use it when a long prompt (for example a Prompt Enhancer rewrite) washes out the reference's art style.

```text
Load Diffusion Model -> LoRA loaders (optional) -> Reference Strength (ZS) -> KSampler
```

| Input | Default | Description |
|-------|--------:|-------------|
| `model` | — | A native Qwen Image 2.1 `MODEL`. |
| `reference_index` | `1` | 1-based order of the reference images on `Text Encode Qwen Image 2.1` (empty inputs are skipped). Chain several nodes for several references. |
| `strength` | `3.0` | `1` = native. Above 1 raises the reference's attention odds, below 1 lowers them, `0` blocks direct attention to its latent tokens. |

- **How it works:** adds `log(strength)` to the target-query → reference-key attention scores before softmax. Text and reference queries are untouched, so the native prefix K/V cache keeps working.
- **Measured on the RX 7600 XT (2026-11-29, 517-word prompt, 1760×1312, refs at native size):**
  - No speed cost: 32.6–34 s/it with or without the node.
  - `3` on the style reference restored the faded style (line weight, face, hair, clothing texture) and still kept the prompt's layout.
  - `4.5`+ starts copying reference details (accessories, the exact face angle), and `6` added line artifacts.
  - Boost only the style reference, not every reference.
- **Conflicts:** Untwisting RoPE (it extends the reference keys, so the node raises an error).
- **Credit:** adapted from `QwenImage21ReferenceStrength` in [ComfyUI-qwen_img_2_1_enhancer](https://github.com/AugmentedRealityCat/ComfyUI-qwen_img_2_1_enhancer) by capitan01R (MIT). The attention logic is unchanged. Its own node id and wrapper key let it load next to the original pack.

---

## Requirements

- ComfyUI with V3 node API support (`comfy_api.latest`)
- Python packages: `Pillow`, `numpy`, `torch`, `requests` (all standard ComfyUI dependencies)
- Optional: [comfyui-custom-scripts](https://github.com/pythongosssss/ComfyUI-Custom-Scripts) — if installed, the Load Text node will share its `text_file_dirs.json` directory configuration.
- For Ollama nodes: [Ollama](https://ollama.com) installed and running.
- For Unsloth nodes: [Unsloth Studio](https://unsloth.ai) installed and running.
- For DFloat11 nodes: a ROCm build of PyTorch (HIP runtime + `libhiprtc` from the `_rocm_sdk_core` wheel or `ROCM_PATH`).
