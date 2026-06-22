import torch
import pandas as pd
import json
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, roc_curve
)
from transformers import BertForSequenceClassification, BertTokenizer
from train import NewsDataset
from torch.utils.data import DataLoader
from config import config

class ModelEvaluator:
    def __init__(self):
        self.device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = BertTokenizer.from_pretrained(config.TOKENIZER_PATH)
        self.model     = BertForSequenceClassification.from_pretrained(config.MODEL_SAVE_PATH).to(self.device)
        self.model.eval()
        os.makedirs(config.REPORTS_PATH, exist_ok=True)

    def evaluate(self):
        test_df     = pd.read_csv(f"{config.DATA_PROCESSED}test.csv")
        test_ds     = NewsDataset(test_df, self.tokenizer)
        test_loader = DataLoader(test_ds, batch_size=32)
        
        all_preds, all_labels, all_probs = [], [], []
        with torch.no_grad():
            for batch in test_loader:
                batch    = {k: v.to(self.device) for k, v in batch.items()}
                outputs  = self.model(**batch)
                probs    = torch.softmax(outputs.logits, dim=1).cpu().numpy()
                preds    = probs.argmax(axis=1)
                all_preds.extend(preds)
                all_labels.extend(batch["labels"].cpu().numpy())
                all_probs.extend(probs[:, 1])  # P(FAKE)
        
        report  = classification_report(all_labels, all_preds, target_names=["REAL", "FAKE"], output_dict=True)
        auc     = roc_auc_score(all_labels, all_probs)
        
        print("\n" + classification_report(all_labels, all_preds, target_names=["REAL", "FAKE"]))
        print(f"ROC-AUC: {auc:.4f}")
        
        # Save metrics
        report["roc_auc"] = auc
        with open(f"{config.REPORTS_PATH}metrics.json", "w") as f:
            json.dump(report, f, indent=2)
        
        self._plot_confusion(all_labels, all_preds)
        self._plot_roc(all_labels, all_probs)
        print("✅ Reports saved to reports/")

    def _plot_confusion(self, y_true, y_pred):
        cm  = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["REAL", "FAKE"], yticklabels=["REAL", "FAKE"])
        plt.title("Confusion Matrix")
        plt.savefig(f"{config.REPORTS_PATH}confusion_matrix.png", dpi=150, bbox_inches="tight")
        plt.close()

    def _plot_roc(self, y_true, y_prob):
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        plt.figure(figsize=(6, 5))
        plt.plot(fpr, tpr, color="steelblue", label=f"AUC = {roc_auc_score(y_true, y_prob):.2f}")
        plt.plot([0, 1], [0, 1], "k--")
        plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
        plt.title("ROC Curve"); plt.legend(); plt.tight_layout()
        plt.savefig(f"{config.REPORTS_PATH}roc_curve.png", dpi=150)
        plt.close()

if __name__ == "__main__":
    evaluator = ModelEvaluator()
    evaluator.evaluate()