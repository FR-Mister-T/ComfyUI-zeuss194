try:
    import folder_paths  # noqa: F401  (only present inside ComfyUI)
except ImportError:  # standalone use (tools/df11_compress.py, tests): codec/hip_backend only
    NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS = {}, {}
else:
    from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
