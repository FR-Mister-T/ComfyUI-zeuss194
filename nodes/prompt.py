from comfy_api.latest import io


class promptConcatZS(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="zs promptConcat",
            category="zeuss194/Prompt",
            inputs=[
                io.String.Input("prompt1", multiline=False, default="", force_input=True, optional=True),
                io.String.Input("prompt2", multiline=False, default="", force_input=True, optional=True),
                # multiline=True so you can press Enter; also supports \n escape
                io.String.Input("separator", multiline=True, default="", optional=True),
            ],
            outputs=[
                io.String.Output("prompt"),
            ],
        )

    @classmethod
    def execute(cls, prompt1="", prompt2="", separator=""):
        if isinstance(prompt1, list):
            prompt1 = prompt1[0] if prompt1 else ""
        if isinstance(prompt2, list):
            prompt2 = prompt2[0] if prompt2 else ""
        separator = separator.replace("\\n", "\n")
        return io.NodeOutput(prompt1 + separator + prompt2)


NODE_CLASS_MAPPINGS = {
    "zs promptConcat": promptConcatZS,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "zs promptConcat": "PromptConcat (ZS)",
}
