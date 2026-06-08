import { app } from "../../../scripts/app.js";

const NODE_NAME = "zs LoadImageFolder";
const THUMB_S   = 90;   // thumbnail size (px)
const THUMB_G   = 3;    // gap between thumbnails
const HDR_H     = 28;   // header height
const FTR_H     = 20;   // footer height
const MIN_H     = 200;  // minimum grid widget height

// ---------------------------------------------------------------------------
// Thumbnail image cache (module-level, shared across all node instances)
// ---------------------------------------------------------------------------
const thumbCache = new Map(); // full_path → HTMLImageElement

function getThumb(fullPath) {
    if (!thumbCache.has(fullPath)) {
        const img = new Image();
        img._loaded = false;
        img._error  = false;
        img.onload  = () => { img._loaded = true;  app.graph.setDirtyCanvas(true, false); };
        img.onerror = () => { img._error  = true;  app.graph.setDirtyCanvas(true, false); };
        img.src = `/zeuss194/image-thumb?path=${encodeURIComponent(fullPath)}&size=${THUMB_S * 2}`;
        thumbCache.set(fullPath, img);
    }
    return thumbCache.get(fullPath);
}

// ---------------------------------------------------------------------------
// Canvas drawing helpers
// ---------------------------------------------------------------------------

function drawRoundRect(ctx, x, y, w, h, r, fill, stroke) {
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, r);
    if (fill)   { ctx.fillStyle   = fill;   ctx.fill();   }
    if (stroke) { ctx.strokeStyle = stroke; ctx.stroke(); }
}

function drawText(ctx, text, x, y, align = "center", color = "#ccc", size = 11) {
    ctx.save();
    ctx.fillStyle = color;
    ctx.font = `${size}px sans-serif`;
    ctx.textAlign = align;
    ctx.textBaseline = "middle";
    ctx.fillText(text, x, y);
    ctx.restore();
}

function drawThumb(ctx, img, dx, dy, dw, dh) {
    if (!img._loaded || img._error) return false;
    const iw = img.naturalWidth, ih = img.naturalHeight;
    if (!iw || !ih) return false;

    ctx.save();
    ctx.beginPath();
    ctx.rect(dx, dy, dw, dh);
    ctx.clip();

    // Blurred cover background — fills letterbox bars
    const scaleCover = Math.max(dw / iw, dh / ih);
    const bw = iw * scaleCover, bh = ih * scaleCover;
    ctx.filter = "blur(1px) brightness(0.6)";
    ctx.drawImage(img, dx + (dw - bw) / 2, dy + (dh - bh) / 2, bw, bh);
    ctx.filter = "none";

    // Sharp contain image on top
    const scaleContain = Math.min(dw / iw, dh / ih);
    const rw = iw * scaleContain, rh = ih * scaleContain;
    ctx.drawImage(img, 0, 0, iw, ih, dx + (dw - rw) / 2, dy + (dh - rh) / 2, rw, rh);

    ctx.restore();
    return true;
}

// Compute grid dimensions from available space
function gridLayout(W, gridH) {
    const cols = Math.max(1, Math.floor((W - THUMB_G) / (THUMB_S + THUMB_G)));
    const rows = Math.max(1, Math.floor((gridH - THUMB_G) / (THUMB_S + THUMB_G)));
    return { cols, rows, perPage: cols * rows };
}

// ---------------------------------------------------------------------------
// Widget show/hide (same splice-based approach as loadText)
// ---------------------------------------------------------------------------

function storeCanonicalOrder(node) {
    node._zsCanonical = [...node.widgets];
}

function hideWidget(node, w) {
    if (!w || !node.widgets) return;
    const idx = node.widgets.indexOf(w);
    if (idx === -1) return;
    node.widgets.splice(idx, 1);
    if (w.inputEl) w.inputEl.style.display = "none";
    if (w.element)  w.element.style.display  = "none";
}

// ---------------------------------------------------------------------------
// Extension
// ---------------------------------------------------------------------------

app.registerExtension({
    name: "zeuss194.LoadImageFolder",

    async beforeRegisterNodeDef(nodeType, nodeData, app) {
        if (nodeData.name !== NODE_NAME) return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            onNodeCreated?.apply(this, arguments);

            const folderWidget   = this.widgets?.find(w => w.name === "folder_path");
            const modeWidget     = this.widgets?.find(w => w.name === "mode");
            const selWidget      = this.widgets?.find(w => w.name === "selected_files");

            // Per-node gallery state
            this._zsFiles    = [];  // [{name, full_path}, ...]
            this._zsPage     = 0;
            this._zsSelected = new Set(); // Set of full_path strings

            // --------------- build gallery canvas widget ---------------
            const node = this;
            const gallery = {
                type: "custom",
                name: "zs_gallery",
                // LiteGraph sets this.last_y before calling draw/mouse
                last_y: 0,

                computeSize(W) {
                    // Return actual rendered height so LiteGraph uses it for mouse hit detection
                    return [W, this._actualH ?? MIN_H];
                },

                draw(ctx, node, W, y, H) {
                    this.last_y = y;

                    // Actual usable height = from y to node bottom
                    const titleH  = (LiteGraph?.NODE_TITLE_HEIGHT ?? 30);
                    const usableH = Math.max(MIN_H, node.size[1] - titleH - y - 8);
                    this._actualH = usableH; // keep computeSize in sync for mouse hit detection

                    const gridH   = usableH - HDR_H - FTR_H;
                    const layout  = gridLayout(W, gridH);
                    this._cols    = layout.cols;
                    this._rows    = layout.rows;
                    this._perPage = layout.perPage;
                    this._W       = W;
                    this._usableH = usableH;

                    // --- background ---
                    ctx.fillStyle = "#181818";
                    ctx.fillRect(0, y, W, usableH);

                    // --- header ---
                    this._drawHeader(ctx, W, y, node._zsFiles, node._zsPage, this._perPage, node._zsSelected);

                    // --- thumbnails ---
                    this._drawGrid(ctx, W, y + HDR_H, gridH, node._zsFiles, node._zsPage, node._zsSelected, layout);

                    // --- footer ---
                    this._drawFooter(ctx, W, y + usableH - FTR_H, node._zsSelected.size, node._zsFiles.length);
                },

                _drawHeader(ctx, W, y, files, page, perPage, selected) {
                    ctx.fillStyle = "#222";
                    ctx.fillRect(0, y, W, HDR_H);

                    const totalPages = Math.max(1, Math.ceil(files.length / (perPage || 1)));
                    const canPrev = page > 0;
                    const canNext = page < totalPages - 1;
                    const cx = W / 2;

                    // ☑ Page (left)
                    const pageStart  = page * perPage;
                    const pageFiles  = files.slice(pageStart, pageStart + perPage);
                    const allPageSel = pageFiles.length > 0 && pageFiles.every(f => selected.has(f.full_path));
                    drawRoundRect(ctx, 4, y + 4, 52, 20, 4, allPageSel ? "#1a3a1a" : "#2a3a2a");
                    drawText(ctx, "☑ Page", 30, y + 14, "center", allPageSel ? "#6d6" : "#8b8");

                    // ☑ All (left)
                    const allSel = files.length > 0 && files.every(f => selected.has(f.full_path));
                    drawRoundRect(ctx, 60, y + 4, 46, 20, 4, allSel ? "#1a3a1a" : "#2a3a2a");
                    drawText(ctx, "☑ All", 83, y + 14, "center", allSel ? "#6d6" : "#8b8");

                    // ◄ Prev  |  Page X / Y  |  Next ►  — centered group
                    drawRoundRect(ctx, cx - 90, y + 4, 44, 20, 4,
                        canPrev ? "#3a3a3a" : "#252525");
                    drawText(ctx, "◄", cx - 68, y + 14, "center",
                        canPrev ? "#ccc" : "#555");

                    drawText(ctx, `${page + 1} / ${totalPages}`, cx, y + 14,
                        "center", "#888");

                    drawRoundRect(ctx, cx + 46, y + 4, 44, 20, 4,
                        canNext ? "#3a3a3a" : "#252525");
                    drawText(ctx, "►", cx + 68, y + 14, "center",
                        canNext ? "#ccc" : "#555");

                    // ✕ Reset (right)
                    drawRoundRect(ctx, W - 116, y + 4, 52, 20, 4, "#3a2020");
                    drawText(ctx, "✕ Reset", W - 90, y + 14, "center", "#e88");

                    // 🔄 Reload (far right)
                    drawRoundRect(ctx, W - 60, y + 4, 56, 20, 4, "#3a3a3a");
                    drawText(ctx, "🔄 Reload", W - 32, y + 14, "center", "#ccc");
                },

                _drawGrid(ctx, W, y, gridH, files, page, selected, layout) {
                    const { cols, perPage } = layout;
                    const start = page * perPage;
                    const end   = Math.min(start + perPage, files.length);

                    for (let i = start; i < end; i++) {
                        const local = i - start;
                        const col   = local % cols;
                        const row   = Math.floor(local / cols);
                        const tx    = THUMB_G + col * (THUMB_S + THUMB_G);
                        const ty    = y + THUMB_G + row * (THUMB_S + THUMB_G);

                        const file = files[i];
                        const img  = getThumb(file.full_path);

                        // Placeholder background
                        ctx.fillStyle = img._loaded ? "#111" : "#2a2a2a";
                        ctx.fillRect(tx, ty, THUMB_S, THUMB_S);

                        // Thumbnail
                        drawThumb(ctx, img, tx, ty, THUMB_S, THUMB_S);

                        // Loading indicator
                        if (!img._loaded && !img._error) {
                            ctx.fillStyle = "rgba(0,0,0,0.4)";
                            ctx.fillRect(tx, ty, THUMB_S, THUMB_S);
                            drawText(ctx, "…", tx + THUMB_S / 2, ty + THUMB_S / 2,
                                "center", "#666", 20);
                        }

                        // Error indicator
                        if (img._error) {
                            drawText(ctx, "✕", tx + THUMB_S / 2, ty + THUMB_S / 2,
                                "center", "#f55", 20);
                        }

                        // Selection highlight
                        if (selected.has(file.full_path)) {
                            ctx.fillStyle = "rgba(0, 160, 255, 0.18)";
                            ctx.fillRect(tx, ty, THUMB_S, THUMB_S);
                            ctx.strokeStyle = "#0af";
                            ctx.lineWidth = 3;
                            ctx.strokeRect(tx + 1, ty + 1, THUMB_S - 2, THUMB_S - 2);
                        }
                    }

                    // Empty state
                    if (files.length === 0) {
                        drawText(ctx, "No images found — enter a folder path and click 🔄",
                            W / 2, y + gridH / 2, "center", "#555", 12);
                    }
                },

                _drawFooter(ctx, W, y, selCount, totalCount) {
                    ctx.fillStyle = "#222";
                    ctx.fillRect(0, y, W, FTR_H);
                    const txt = selCount > 0
                        ? `${selCount} selected  ·  ${totalCount} images`
                        : `${totalCount} images`;
                    drawText(ctx, txt, W / 2, y + FTR_H / 2, "center", "#777", 11);
                },

                mouse(event, pos, node) {
                    if (event.type !== "pointerdown") return false;

                    const [mx, my] = pos;
                    const y     = this.last_y;
                    const W     = this._W     ?? node.size[0];
                    const usableH = this._usableH ?? MIN_H;

                    // Ignore clicks outside widget bounds
                    if (my < y || my > y + usableH) return false;

                    // --- header clicks ---
                    if (my >= y && my < y + HDR_H) {
                        const files      = node._zsFiles;
                        const perPage    = this._perPage || 1;
                        const totalPages = Math.max(1, Math.ceil(files.length / perPage));
                        const cx         = W / 2;

                        if (mx >= 4 && mx <= 56) {
                            // ☑ Page
                            const start   = node._zsPage * perPage;
                            const pageFls = files.slice(start, start + perPage);
                            const allSel  = pageFls.every(f => node._zsSelected.has(f.full_path));
                            pageFls.forEach(f =>
                                allSel ? node._zsSelected.delete(f.full_path)
                                       : node._zsSelected.add(f.full_path)
                            );
                            syncSelection(node);
                            app.graph.setDirtyCanvas(true, false);

                        } else if (mx >= 60 && mx <= 106) {
                            // ☑ All
                            const allSel = files.every(f => node._zsSelected.has(f.full_path));
                            files.forEach(f =>
                                allSel ? node._zsSelected.delete(f.full_path)
                                       : node._zsSelected.add(f.full_path)
                            );
                            syncSelection(node);
                            app.graph.setDirtyCanvas(true, false);

                        } else if (mx >= cx - 90 && mx <= cx - 46 && node._zsPage > 0) {
                            // ◄ Prev
                            node._zsPage--;
                            app.graph.setDirtyCanvas(true, false);

                        } else if (mx >= cx + 46 && mx <= cx + 90 && node._zsPage < totalPages - 1) {
                            // Next ►
                            node._zsPage++;
                            app.graph.setDirtyCanvas(true, false);

                        } else if (mx >= W - 116 && mx <= W - 64) {
                            // ✕ Reset
                            node._zsSelected = new Set();
                            syncSelection(node);
                            app.graph.setDirtyCanvas(true, false);

                        } else if (mx >= W - 60) {
                            // 🔄 Reload
                            refreshGallery(node, folderWidget?.value ?? "");
                        }
                        return true;
                    }

                    // --- grid clicks ---
                    const gridY = y + HDR_H;
                    if (my < gridY || my > y + usableH - FTR_H) return false;

                    const localX = mx;
                    const localY = my - gridY;
                    const col = Math.floor((localX - THUMB_G) / (THUMB_S + THUMB_G));
                    const row = Math.floor((localY - THUMB_G) / (THUMB_S + THUMB_G));

                    if (col < 0 || col >= (this._cols ?? 1)) return false;

                    // Check click is within the actual thumb area (not the gap)
                    const tx = THUMB_G + col * (THUMB_S + THUMB_G);
                    const ty = THUMB_G + row * (THUMB_S + THUMB_G);
                    if (localX < tx || localX > tx + THUMB_S ||
                        localY < ty || localY > ty + THUMB_S) return false;

                    const fileIdx = node._zsPage * this._perPage + row * this._cols + col;
                    if (fileIdx >= node._zsFiles.length) return false;

                    const file = node._zsFiles[fileIdx];
                    const mode = modeWidget?.value;

                    if (mode === "single") {
                        // replace — only one image at a time
                        node._zsSelected = new Set([file.full_path]);
                    } else {
                        // series or batch — toggle
                        if (node._zsSelected.has(file.full_path)) {
                            node._zsSelected.delete(file.full_path);
                        } else {
                            node._zsSelected.add(file.full_path);
                        }
                    }

                    syncSelection(node, selWidget);
                    app.graph.setDirtyCanvas(true, false);
                    return true;
                },
            };

            this.addCustomWidget(gallery);
            this._zsGallery = gallery;
            storeCanonicalOrder(this);

            // Keep selected_files in node.widgets so its value is serialized,
            // but collapse it visually so users never see it
            if (selWidget) {
                selWidget.computeSize = () => [0, -4];
                if (selWidget.inputEl) selWidget.inputEl.style.display = "none";
                if (selWidget.element)  selWidget.element.style.display  = "none";
            }

            // Watch folder_path changes
            if (folderWidget) {
                const origCb = folderWidget.callback;
                folderWidget.callback = (value) => {
                    origCb?.call(folderWidget, value);
                    refreshGallery(this, value);
                };
                folderWidget.inputEl?.addEventListener("input", (e) => {
                    clearTimeout(this._zsFolderDebounce);
                    this._zsFolderDebounce = setTimeout(
                        () => refreshGallery(node, e.target.value), 600
                    );
                });
            }

            // Initial load
            refreshGallery(this, folderWidget?.value ?? "");
        };

        // --- restore state on workflow load ---
        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            onConfigure?.apply(this, arguments);
            requestAnimationFrame(() => {
                const selWidget    = this.widgets?.find(w => w.name === "selected_files");
                const folderWidget = this.widgets?.find(w => w.name === "folder_path");

                // Restore selection from saved widget value
                try {
                    const saved = JSON.parse(selWidget?.value ?? "[]");
                    this._zsSelected = new Set(Array.isArray(saved) ? saved : []);
                } catch (_) {
                    this._zsSelected = new Set();
                }

                // Reload gallery
                refreshGallery(this, folderWidget?.value ?? "");
            });
        };
    },
});

// ---------------------------------------------------------------------------
// Gallery refresh (fetch file list, update node state, redraw)
// ---------------------------------------------------------------------------

async function refreshGallery(node, folderPath) {
    let url = "/zeuss194/folder-images";
    if (folderPath?.trim()) {
        url += `?path=${encodeURIComponent(folderPath.trim())}`;
    }
    try {
        const r = await fetch(url);
        if (!r.ok) { node._zsFiles = []; }
        else        { node._zsFiles = await r.json(); }
    } catch (_) {
        node._zsFiles = [];
    }
    // Reset page and clear stale selection entries
    node._zsPage = 0;
    const validPaths = new Set(node._zsFiles.map(f => f.full_path));
    node._zsSelected = new Set([...node._zsSelected].filter(p => validPaths.has(p)));

    // Sync selection back to widget
    syncSelection(node);

    app.graph.setDirtyCanvas(true, false);
}

function syncSelection(node, selWidget) {
    const w = selWidget ?? node.widgets?.find(w => w.name === "selected_files");
    if (w) w.value = JSON.stringify([...node._zsSelected]);
}
