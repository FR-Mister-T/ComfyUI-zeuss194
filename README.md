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

## Requirements

- ComfyUI with V3 node API support (`comfy_api.latest`)
- Python packages: `Pillow`, `numpy`, `torch` (all standard ComfyUI dependencies)
- Optional: [comfyui-custom-scripts](https://github.com/pythongosssss/ComfyUI-Custom-Scripts) — if installed, the Load Text node will share its `text_file_dirs.json` directory configuration.
