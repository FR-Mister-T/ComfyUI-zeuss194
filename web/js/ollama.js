import { app } from "/scripts/app.js";

app.registerExtension({
  name: "Zs.OllamaNode",
  async beforeRegisterNodeDef(nodeType, nodeData, app) {
    if (["ZsOllamaConnectivity"].includes(nodeData.name)) {
      const originalNodeCreated = nodeType.prototype.onNodeCreated;
      nodeType.prototype.onNodeCreated = async function () {
        if (originalNodeCreated) {
          originalNodeCreated.apply(this, arguments);
        }

        const urlWidget = this.widgets.find((w) => w.name === "url");
        const modelWidget = this.widgets.find((w) => w.name === "model");
        const refreshButtonWidget = this.addWidget("button", "🔄 Reconnect");

        const fetchModels = async (url) => {
          const response = await fetch("/zs_ollama/get_models", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ url }),
          });
          if (response.ok) {
            return await response.json();
          } else {
            throw new Error(response);
          }
        };

        const updateModels = async () => {
          refreshButtonWidget.name = "⏳ Fetching...";
          const url = urlWidget.value;
          let models = [];
          try {
            models = await fetchModels(url);
          } catch (error) {
            console.error("Error fetching Ollama models:", error);
            app.extensionManager.toast.add({
              severity: "error",
              summary: "Ollama connection error",
              detail: "Make sure Ollama server is running",
              life: 5000,
            });
            refreshButtonWidget.name = "🔄 Reconnect";
            this.setDirtyCanvas(true);
            return;
          }

          const prevValue = modelWidget.value;
          modelWidget.options.values = models;

          if (models.includes(prevValue)) {
            modelWidget.value = prevValue;
          } else if (models.length > 0) {
            modelWidget.value = models[0];
          }

          refreshButtonWidget.name = "🔄 Reconnect";
          this.setDirtyCanvas(true);
        };

        urlWidget.callback = updateModels;
        refreshButtonWidget.callback = updateModels;
        await updateModels();
      };
    }
  },
});
