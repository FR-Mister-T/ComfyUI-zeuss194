import os
import json
import glob
from aiohttp import web
from server import PromptServer
import folder_paths
from comfy_api.latest import io


# ---------------------------------------------------------------------------
# Directory config (reuses pysssss text_file_dirs.json when available)
# ---------------------------------------------------------------------------

def _load_dirs() -> dict:
    pysssss_cfg = os.path.join(
        folder_paths.base_path, "custom_nodes",
        "comfyui-custom-scripts", "user", "text_file_dirs.json"
    )
    if os.path.isfile(pysssss_cfg):
        with open(pysssss_cfg, "r", encoding="utf-8") as f:
            return json.loads(f.read())
    return {
        "input":  "$input/**/*.txt",
        "output": "$output/**/*.txt",
    }


def _resolve_pattern(pattern: str) -> str:
    pattern = pattern.replace("$input",  folder_paths.get_input_directory())
    pattern = pattern.replace("$output", folder_paths.get_output_directory())
    pattern = pattern.replace("$temp",   folder_paths.get_temp_directory())
    return pattern


def _dir_root(pattern: str) -> str:
    p = _resolve_pattern(pattern).replace("/**/", "/")
    return os.path.split(os.path.abspath(p))[0]


def _list_files(dir_name: str) -> list[str]:
    dirs = _load_dirs()
    if dir_name not in dirs:
        return ["[none]"]
    pattern   = _resolve_pattern(dirs[dir_name])
    recursive = "/**/" in dirs[dir_name]
    root      = _dir_root(dirs[dir_name])
    files     = list(map(lambda p: os.path.relpath(p, root),
                         glob.glob(pattern, recursive=recursive)))
    return files or ["[none]"]


def _resolve_file(dir_name: str, file_name: str) -> str:
    dirs = _load_dirs()
    if dir_name not in dirs:
        raise KeyError(f"Unknown dir: {dir_name!r}")
    root = _dir_root(dirs[dir_name])
    os.makedirs(root, exist_ok=True)
    full = os.path.abspath(os.path.join(root, file_name))
    if os.path.commonpath([root]) != os.path.commonpath([root, full]):
        raise ReferenceError("Path traversal detected")
    return full


def _active_path(root_dir: str, file: str, file_path: str) -> str:
    if file_path and file_path.strip():
        return os.path.abspath(file_path.strip())
    if file and file != "[none]":
        return _resolve_file(root_dir, file)
    raise ValueError("No file selected and no direct path provided")


# ---------------------------------------------------------------------------
# Server routes
# ---------------------------------------------------------------------------

@PromptServer.instance.routes.get("/zeuss194/text-dirs")
async def _route_text_dirs(request):
    return web.json_response(list(_load_dirs().keys()))


@PromptServer.instance.routes.get("/zeuss194/text-files/{dir_name}")
async def _route_text_files(request):
    return web.json_response(_list_files(request.match_info["dir_name"]))


@PromptServer.instance.routes.get("/zeuss194/load-text")
async def _route_load_text(request):
    path = request.query.get("path", "").strip()
    if path:
        path = os.path.abspath(path)
    else:
        dir_name  = request.query.get("dir", "").strip()
        file_name = request.query.get("file", "").strip()
        if not dir_name or not file_name or file_name == "[none]":
            return web.json_response({"error": "No path or dir+file provided"}, status=400)
        try:
            path = _resolve_file(dir_name, file_name)
        except Exception as e:
            return web.json_response({"error": str(e)}, status=400)

    if not os.path.isfile(path):
        return web.json_response({"error": "File not found"}, status=404)
    try:
        with open(path, "r", encoding="utf-8") as f:
            return web.json_response({"content": f.read()})
    except Exception as e:
        return web.json_response({"error": str(e)}, status=500)


@PromptServer.instance.routes.post("/zeuss194/save-text")
async def _route_save_text(request):
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON body"}, status=400)

    dir_name  = data.get("dir", "").strip()
    file_name = data.get("file", "").strip()
    content   = data.get("content", "")

    if not file_name:
        return web.json_response({"error": "No filename provided"}, status=400)

    # Ensure .txt extension
    if not file_name.lower().endswith(".txt"):
        file_name += ".txt"

    try:
        if dir_name:
            path = _resolve_file(dir_name, file_name)
        else:
            path = os.path.abspath(file_name)

        if os.path.exists(path):
            return web.json_response({"error": f"File already exists: {file_name}"}, status=409)

        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return web.json_response({"success": True, "path": path, "file": file_name})
    except Exception as e:
        return web.json_response({"error": str(e)}, status=500)


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------

class LoadTextZS(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        dirs = list(_load_dirs().keys())
        return io.Schema(
            node_id="zs LoadText",
            display_name="Load Text (ZS)",
            category="zeuss194/Text",
            description="Load a text file via directory selector or direct path. Supports in-node preview, edit, and file creation.",
            inputs=[
                io.Combo.Input(
                    "root_dir",
                    options=dirs,
                    default=dirs[0] if dirs else None,
                    tooltip="Pre-configured text directory",
                ),
                io.Combo.Input(
                    "file",
                    options=["[none]"],
                    default="[none]",
                    tooltip="File inside the selected directory (updated dynamically)",
                ),
                io.String.Input(
                    "file_path",
                    default="",
                    multiline=False,
                    optional=True,
                    tooltip="Direct file path — overrides root_dir + file when set",
                ),
                io.Boolean.Input(
                    "enable_edit",
                    default=False,
                    label_on="Edit: ON",
                    label_off="Edit: OFF",
                    tooltip="Show an editable copy of the loaded text; its content is sent to the text_edit output",
                ),
                io.String.Input(
                    "text_edit_value",
                    default="",
                    multiline=True,
                    optional=True,
                    tooltip="Editable content — shown when Edit is ON. Populate from file, edit freely.",
                ),
                io.Boolean.Input(
                    "enable_create",
                    default=False,
                    label_on="Create: ON",
                    label_off="Create: OFF",
                    tooltip="Show fields to create a new .txt file in the selected directory",
                ),
                io.String.Input(
                    "new_file_name",
                    default="new_file",
                    optional=True,
                    tooltip="Name for the new file (.txt added automatically)",
                ),
                io.String.Input(
                    "new_file_content",
                    default="",
                    multiline=True,
                    optional=True,
                    tooltip="Content to write into the new file",
                ),
            ],
            outputs=[
                io.String.Output("text"),
                io.String.Output("text_edit"),
            ],
        )

    @classmethod
    def validate_inputs(cls, **kwargs) -> bool | str:
        # file combo is dynamically populated client-side; skip static list validation
        return True

    @classmethod
    def fingerprint_inputs(cls, root_dir="", file="[none]", file_path="", **kwargs):
        try:
            path = _active_path(root_dir, file, file_path)
        except Exception:
            return ""
        return os.path.getmtime(path) if os.path.isfile(path) else ""

    @classmethod
    def execute(cls, root_dir="", file="[none]", file_path="",
                enable_edit=False, text_edit_value="",
                enable_create=False, new_file_name="", new_file_content=""):
        content = ""
        try:
            path = _active_path(root_dir, file, file_path)
            if os.path.isfile(path):
                with open(path, "r", encoding="utf-8") as f:
                    content = f.read()
        except (ValueError, KeyError):
            pass  # No file configured — valid when node is used for creation only

        text_edit = text_edit_value if (enable_edit and text_edit_value) else content
        return io.NodeOutput(content, text_edit)


NODE_CLASS_MAPPINGS = {
    "zs LoadText": LoadTextZS,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "zs LoadText": "Load Text (ZS)",
}
