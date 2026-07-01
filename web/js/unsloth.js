import { app } from "/scripts/app.js";

app.registerExtension({
  name: "Zs.UnslothNode",
  async beforeRegisterNodeDef(nodeType, nodeData, app) {
    if (!["ZsUnslothConnectivity"].includes(nodeData.name)) return;

    const originalNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = async function () {
      if (originalNodeCreated) originalNodeCreated.apply(this, arguments);

      const urlWidget      = this.widgets.find((w) => w.name === "url");
      const modelWidget    = this.widgets.find((w) => w.name === "model");
      const passwordWidget = this.widgets.find((w) => w.name === "password");
      const apiKeyWidget   = this.widgets.find((w) => w.name === "api_key");
      const refreshBtn     = this.addWidget("button", "🔄 Reconnect");

      const fetchModels = async (url, password, apiKey) => {
        const response = await fetch("/zs_unsloth/get_models", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ url, password, api_key: apiKey }),
        });
        const data = await response.json();
        if (response.status === 401) {
          throw { type: "auth", message: data.message || "API key required." };
        }
        if (!response.ok) throw new Error(data.error || response.statusText);
        return data; // { local: [...], hub: [...] }
      };

      const updateModels = async () => {
        refreshBtn.name = "⏳ Fetching…";
        const url      = urlWidget.value;
        const password = passwordWidget ? passwordWidget.value : "";
        const apiKey   = apiKeyWidget   ? apiKeyWidget.value   : "";

        let result = { local: [], hub: [] };

        try {
          result = await fetchModels(url, password, apiKey);
        } catch (err) {
          console.error("[ZsUnslothConnectivity] Failed to fetch models:", err);
          if (err && err.type === "auth") {
            app.extensionManager.toast.add({
              severity: "error",
              summary: "Unsloth Studio — authentication required",
              detail: "Enter your Unsloth Studio web UI password in the password field, or generate an API key in Studio Settings → API Keys.",
              life: 12000,
            });
          } else {
            app.extensionManager.toast.add({
              severity: "error",
              summary: "Unsloth Studio connection error",
              detail: "Make sure Unsloth Studio is running at the URL specified and try again.",
              life: 5000,
            });
          }
          refreshBtn.name = "🔄 Reconnect";
          this.setDirtyCanvas(true);
          return;
        }

        const localModels  = Array.isArray(result.local)  ? result.local  : [];
        const hfModels     = Array.isArray(result.hf)     ? result.hf     : [];
        const hubModels    = Array.isArray(result.hub)    ? result.hub    : [];
        const ollamaModels = Array.isArray(result.ollama) ? result.ollama : [];

        // Build flat combo list.  Order: local paths → hub → HF cache → Ollama.
        // HF cache comes after hub because it may include noise (CLIP, aesthetic
        // scorers, SAM2, etc.) and can trigger network activity at load time.
        // Ollama blobs come last with a warning — may not load in llama.cpp.
        const allModels = [];
        if (localModels.length > 0) {
          allModels.push("── Local (on disk) ──");
          allModels.push(...localModels);
        }
        if (hubModels.length > 0) {
          allModels.push("── Hub (downloadable) ──");
          allModels.push(...hubModels);
        }
        if (hfModels.length > 0) {
          allModels.push("── HF cache (may include non-LLM models) ──");
          allModels.push(...hfModels);
        }
        if (ollamaModels.length > 0) {
          allModels.push("── Ollama links ⚠ may not work ──");
          allModels.push(...ollamaModels);
        }

        if (allModels.length === 0) {
          app.extensionManager.toast.add({
            severity: "warn",
            summary: "No models found",
            detail: "Unsloth Studio returned no models. Make sure the server is reachable and try again.",
            life: 7000,
          });
          refreshBtn.name = "🔄 Reconnect";
          this.setDirtyCanvas(true);
          return;
        }

        // Pick a valid default — never land on a separator
        const prev = modelWidget.value;
        const isReal = (v) => v && !v.startsWith("──");
        const firstReal = allModels.find(isReal) || allModels[0];

        modelWidget.options.values = allModels;
        modelWidget.value = (isReal(prev) && allModels.includes(prev)) ? prev : firstReal;

        // Contextual toast
        const nLocal  = localModels.length;
        const nHf     = hfModels.length;
        const nHub    = hubModels.length;
        const nOllama = ollamaModels.length;
        const parts   = [];
        if (nLocal  > 0) parts.push(`${nLocal} local`);
        if (nHub    > 0) parts.push(`${nHub} hub`);
        if (nHf     > 0) parts.push(`${nHf} HF cache`);
        if (nOllama > 0) parts.push(`${nOllama} Ollama ⚠`);

        const hasGoodModels = nLocal > 0 || nHub > 0;
        const hasWarnings   = nOllama > 0 || nHf > 0;
        const details = [];
        if (nLocal > 0)  details.push("Local path models load from disk with no network activity.");
        if (nHub   > 0)  details.push("Hub models will be downloaded on first use.");
        if (nHf    > 0)  details.push("HF cache entries may include non-LLM models (CLIP, etc.) and can trigger network checks — prefer local path or hub models.");
        if (nOllama > 0) details.push("Ollama-linked models may fail to load in llama.cpp — use a HuggingFace GGUF instead when possible.");

        app.extensionManager.toast.add({
          severity: hasWarnings ? (hasGoodModels ? "warn" : "error") : (nLocal > 0 ? "success" : "info"),
          summary:  `Unsloth Studio — ${parts.join(", ")}`,
          detail:   details.join(" "),
          life:     hasWarnings ? 10000 : 4000,
        });

        refreshBtn.name = "🔄 Reconnect";
        this.setDirtyCanvas(true);
      };

      urlWidget.callback      = updateModels;
      refreshBtn.callback     = updateModels;
      if (passwordWidget) passwordWidget.callback = updateModels;
      if (apiKeyWidget)   apiKeyWidget.callback   = updateModels;

      await updateModels();
    };
  },
});
