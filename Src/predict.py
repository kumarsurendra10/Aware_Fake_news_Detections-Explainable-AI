import torch
from transformers import BertForSequenceClassification, BertTokenizer
from config import config

class FakeNewsPredictor:
    def __init__(self):
        self.device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = BertTokenizer.from_pretrained(config.TOKENIZER_PATH)
        self.model     = BertForSequenceClassification.from_pretrained(config.MODEL_SAVE_PATH).to(self.device)
        self.model.eval()

    def predict(self, text: str) -> dict:
        inputs = self.tokenizer(
            text, max_length=config.MAX_LENGTH,
            padding="max_length", truncation=True, return_tensors="pt"
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            logits = self.model(**inputs).logits
            probs  = torch.softmax(logits, dim=1).squeeze().cpu().tolist()
        
        label_idx = int(torch.argmax(torch.tensor(probs)))
        return {
            "label":       config.ID2LABEL[label_idx],
            "confidence":  round(probs[label_idx] * 100, 2),
            "prob_real":   round(probs[0] * 100, 2),
            "prob_fake":   round(probs[1] * 100, 2),
        }