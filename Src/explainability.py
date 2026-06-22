import shap
import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from transformers import BertForSequenceClassification, BertTokenizer, pipeline
from config import config

class SHAPExplainer:
    def __init__(self):
        os.makedirs(f"{config.REPORTS_PATH}shap_plots/", exist_ok=True)
        
        # Use HuggingFace pipeline — compatible with SHAP TextMasker
        self.pipe = pipeline(
            "text-classification",
            model=config.MODEL_SAVE_PATH,
            tokenizer=config.TOKENIZER_PATH,
            return_all_scores=True,
            device=0 if torch.cuda.is_available() else -1,
        )
        self.explainer = shap.Explainer(self.pipe)

    def explain(self, text: str, save_path: str = None):
        """Return SHAP values for a single text input."""
        shap_values = self.explainer([text])
        return shap_values

    def plot_text(self, text: str, label: str = "FAKE", save_path: str = None):
        """Generate text SHAP plot showing token contributions."""
        shap_values = self.explain(text)
        
        # Pick class index
        class_idx = 1 if label == "FAKE" else 0
        
        fig, ax = plt.subplots(figsize=(14, 3))
        shap.plots.text(shap_values[0, :, class_idx], display=False)
        
        if save_path:
            plt.savefig(save_path, bbox_inches="tight", dpi=150)
            plt.close()
        return shap_values

    def get_top_tokens(self, text: str, label: str = "FAKE", top_n: int = 10) -> list:
        """Return list of (token, shap_value) sorted by importance."""
        shap_values = self.explain(text)
        class_idx   = 1 if label == "FAKE" else 0
        
        tokens = shap_values.data[0]
        values = shap_values.values[0, :, class_idx]
        
        pairs = sorted(zip(tokens, values), key=lambda x: abs(x[1]), reverse=True)
        return pairs[:top_n]

    def waterfall_plot(self, text: str, label: str = "FAKE"):
        """Waterfall chart for a prediction."""
        shap_values = self.explain(text)
        class_idx   = 1 if label == "FAKE" else 0
        shap.plots.waterfall(shap_values[0, :, class_idx])

if __name__ == "__main__":
    explainer = SHAPExplainer()
    sample = "Breaking: Scientists discover cure for all diseases in 24 hours!"
    top = explainer.get_top_tokens(sample, label="FAKE")
    print("Top tokens contributing to FAKE prediction:")
    for token, val in top:
        print(f"  '{token}': {val:.4f}")