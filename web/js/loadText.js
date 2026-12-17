import { app } from "../../../scripts/app.js";
import { ComfyWidgets } from "../../../scripts/widgets.js";

const NODE_NAME = "zs LoadText";

// ---------------------------------------------------------------------------
// Helpers — fetch
// ---------------------------------------------------------------------------

async function fetchPreview({ path, dir, file }) {
    try {
        let url;
        if (path?.trim()) {
            url = `/zeuss194/load-text?path=${encodeURIComponent(path.trim())}`;
        } else if (dir && file && file !== "[none]") {
            url = `/zeuss194/load-text?dir=${encodeURIComponent(dir)}&file=${encodeURIComponent(file)}`;
        } else {
            return "";
        }
        const r = await fetch(url);
        const data = await r.json();
        return data.error ? `[Error: ${data.error}]` : data.content;
    } catch (e) {
        return `[Error: ${e.message}]`;
    }
}

async function refreshFileList(rootDirWidget, fileWidget) {
    if (!rootDirWidget?.value) return;
    try {
        const r = await fetch(`/zeuss194/text-files/${encodeURIComponent(rootDirWidget.value)}`);
        const files = await r.json();
        fileWidget.options.values = files;
        if (!files.includes(fileWidget.value)) {
            fileWidget.value = files[0] ?? "[none]";
        }
    } catch (_) { /* ignore */ }
}

// ---------------------------------------------------------------------------
// Helpers — widget show / hide via splice (works in both LiteGraph and Vue)
// ---------------------------------------------------------------------------

function storeCanonicalOrder(node) {
    // Call once after ALL widgets (including JS-added) are in place
    node._zsCanonical = [...node.widgets];
}

function hideWidget(node, w) {
    if (!w || !node.widgets) return;
    const idx = node.widgets.indexOf(w);
    if (idx === -1) return; // already hidden
    node.widgets.splice(idx, 1);
    if (w.inputEl) w.inputEl.style.display = "none";
    if (w.element)  w.element.style.display  = "none";
}

function showWidget(node, w) {
    if (!w || !node.widgets || node.widgets.includes(w)) return;
    // Re-insert at the correct position by scanning canonical predecessors
    const canon = node._zsCanonical ?? [];
    const wIdx  = canon.indexOf(w);
    let insertAt = 0;
    for (let i = wIdx - 1; i >= 0; i--) {
        const pos = node.widgets.indexOf(canon[i]);
        if (pos !== -1) { insertAt = pos + 1; break; }
    }
    node.widgets.splice(insertAt, 0, w);
    if (w.inputEl) w.inputEl.style.display = "";
    if (w.element)  w.element.style.display  = "";
}

function resizeNode(node) {
    requestAnimationFrame(() => {
        const sz = node.computeSize();
        if (sz[0] < node.size[0]) sz[0] = node.size[0];
        if (sz[1] < node.size[1]) sz[1] = node.size[1];
        node.onResize?.(sz);
        app.graph.setDirtyCanvas(true, false);
    });
}

// ---------------------------------------------------------------------------
// Extension
// ---------------------------------------------------------------------------

app.registerExtension({
    name: "zeuss194.LoadText",

    async beforeRegisterNodeDef(nodeType, nodeData, app) {
        if (nodeData.name !== NODE_NAME) return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            onNodeCreated?.apply(this, arguments);

            // --- grab schema widgets ---
            const rootDirWidget    = this.widgets?.find(w => w.name === "root_dir");
            const fileWidget       = this.widgets?.find(w => w.name === "file");
            const pathWidget       = this.widgets?.find(w => w.name === "file_path");
            const editToggle       = this.widgets?.find(w => w.name === "enable_edit");
            const editValueWidget  = this.widgets?.find(w => w.name === "text_edit_value");
            const createToggle     = this.widgets?.find(w => w.name === "enable_create");
            const newNameWidget    = this.widgets?.find(w => w.name === "new_file_name");
            const newContentWidget = this.widgets?.find(w => w.name === "new_file_content");

            // --- read-only preview widget (appended after schema widgets) ---
            const previewWidget = ComfyWidgets["STRING"](
                this, "preview", ["STRING", { multiline: true }], app
            ).widget;
            previewWidget.inputEl.readOnly = true;
            previewWidget.inputEl.style.opacity = 0.6;
            previewWidget.inputEl.placeholder = "File content preview…";
            previewWidget.value = "";
            this._zsPreview = previewWidget;

            // --- save button ---
            const saveBtn = this.addWidget("button", "💾 Save New File", null, async () => {
                const dir      = rootDirWidget?.value ?? "";
                const fileName = newNameWidget?.value?.trim() ?? "";
                const content  = newContentWidget?.value ?? "";

                const setLabel = (label) => {
                    saveBtn.name = label;
                    app.graph.setDirtyCanvas(true, false);
                };

                if (!fileName) {
                    setLabel("⚠️ Enter a filename first");
                    setTimeout(() => setLabel("💾 Save New File"), 2500);
                    return;
                }
                try {
                    const r = await fetch("/zeuss194/save-text", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ dir, file: fileName, content }),
                    });
                    const data = await r.json();
                    if (data.error) {
                        setLabel(`⚠️ ${data.error}`);
                        setTimeout(() => setLabel("💾 Save New File"), 3000);
                    } else {
                        setLabel("✅ Saved!");
                        setTimeout(() => setLabel("💾 Save New File"), 2000);
                        await refreshFileList(rootDirWidget, fileWidget);
                        resizeNode(this);
                    }
                } catch (e) {
                    setLabel(`⚠️ ${e.message}`);
                    setTimeout(() => setLabel("💾 Save New File"), 3000);
                }
                app.graph.setDirtyCanvas(true, false);
            });
            this._zsSaveBtn = saveBtn;

            // Lock in canonical widget order BEFORE any hiding
            storeCanonicalOrder(this);

            // --- preview / schedule helpers ---
            const getPreviewArgs = () => ({
                path: pathWidget?.value,
                dir:  rootDirWidget?.value,
                file: fileWidget?.value,
            });

            const updatePreview = async () => {
                previewWidget.value = await fetchPreview(getPreviewArgs());
                resizeNode(this);
            };

            let previewDebounce;
            const schedulePreview = () => {
                clearTimeout(previewDebounce);
                previewDebounce = setTimeout(updatePreview, 450);
            };

            // --- apply initial visibility ---
            const applyVisibility = (editOn, createOn) => {
                // edit section
                if (editOn) showWidget(this, editValueWidget);
                else        hideWidget(this, editValueWidget);
                // create section
                if (createOn) {
                    showWidget(this, newNameWidget);
                    showWidget(this, newContentWidget);
                    showWidget(this, saveBtn);
                } else {
                    hideWidget(this, newNameWidget);
                    hideWidget(this, newContentWidget);
                    hideWidget(this, saveBtn);
                }
                resizeNode(this);
            };

            applyVisibility(editToggle?.value ?? false, createToggle?.value ?? false);

            // --- callbacks ---

            if (rootDirWidget) {
                const orig = rootDirWidget.callback;
                rootDirWidget.callback = async (value) => {
                    orig?.call(rootDirWidget, value);
                    await refreshFileList(rootDirWidget, fileWidget);
                    schedulePreview();
                    resizeNode(this);
                };
                refreshFileList(rootDirWidget, fileWidget);
            }

            if (fileWidget) {
                const orig = fileWidget.callback;
                fileWidget.callback = (value) => {
                    orig?.call(fileWidget, value);
                    schedulePreview();
                };
            }

            if (pathWidget) {
                const orig = pathWidget.callback;
                pathWidget.callback = (value) => {
                    orig?.call(pathWidget, value);
                    schedulePreview();
                };
                pathWidget.inputEl?.addEventListener("input", schedulePreview);
            }

            if (editToggle) {
                const orig = editToggle.callback;
                editToggle.callback = async (value) => {
                    orig?.call(editToggle, value);
                    if (value) {
                        showWidget(this, editValueWidget);
                        // pre-populate with current file content, but don't clobber existing edits
                        if (editValueWidget && !editValueWidget.value) {
                            editValueWidget.value = await fetchPreview(getPreviewArgs());
                        }
                    } else {
                        hideWidget(this, editValueWidget);
                    }
                    resizeNode(this);
                };
            }

            if (createToggle) {
                const orig = createToggle.callback;
                createToggle.callback = (value) => {
                    orig?.call(createToggle, value);
                    if (value) {
                        showWidget(this, newNameWidget);
                        showWidget(this, newContentWidget);
                        showWidget(this, saveBtn);
                    } else {
                        hideWidget(this, newNameWidget);
                        hideWidget(this, newContentWidget);
                        hideWidget(this, saveBtn);
                    }
                    resizeNode(this);
                };
            }
        };

        // --- restore state on workflow load ---
        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            onConfigure?.apply(this, arguments);
            requestAnimationFrame(async () => {
                const rootDirWidget    = this.widgets?.find(w => w.name === "root_dir")
                                      ?? this._zsCanonical?.find(w => w.name === "root_dir");
                const fileWidget       = this.widgets?.find(w => w.name === "file")
                                      ?? this._zsCanonical?.find(w => w.name === "file");
                const pathWidget       = this.widgets?.find(w => w.name === "file_path")
                                      ?? this._zsCanonical?.find(w => w.name === "file_path");
                const editToggle       = this.widgets?.find(w => w.name === "enable_edit")
                                      ?? this._zsCanonical?.find(w => w.name === "enable_edit");
                const editValueWidget  = this._zsCanonical?.find(w => w.name === "text_edit_value");
                const createToggle     = this.widgets?.find(w => w.name === "enable_create")
                                      ?? this._zsCanonical?.find(w => w.name === "enable_create");
                const newNameWidget    = this._zsCanonical?.find(w => w.name === "new_file_name");
                const newContentWidget = this._zsCanonical?.find(w => w.name === "new_file_content");
                const saveBtn          = this._zsSaveBtn;
                const previewWidget    = this._zsPreview;

                const editOn   = editToggle?.value   ?? false;
                const createOn = createToggle?.value ?? false;

                // edit section
                if (editOn) showWidget(this, editValueWidget);
                else        hideWidget(this, editValueWidget);

                // create section
                if (createOn) {
                    showWidget(this, newNameWidget);
                    showWidget(this, newContentWidget);
                    if (saveBtn) showWidget(this, saveBtn);
                } else {
                    hideWidget(this, newNameWidget);
                    hideWidget(this, newContentWidget);
                    if (saveBtn) hideWidget(this, saveBtn);
                }

                if (rootDirWidget && fileWidget) {
                    await refreshFileList(rootDirWidget, fileWidget);
                }

                if (previewWidget) {
                    previewWidget.value = await fetchPreview({
                        path: pathWidget?.value,
                        dir:  rootDirWidget?.value,
                        file: fileWidget?.value,
                    });
                }

                resizeNode(this);
            });
        };
    },
});
