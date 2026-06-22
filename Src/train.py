import os
import torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from transformers import (
    BertForSequenceClassification,
    BertTokenizer,
    AdamW,
    get_linear_schedule_with_warmup
)
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm
from config import config

class NewsDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer: BertTokenizer):
        self.encodings = tokenizer(
            df["text"].tolist(),
            max_length=config.MAX_LENGTH,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        self.labels = torch.tensor(df["label"].values, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids":      self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "token_type_ids": self.encodings["token_type_ids"][idx],
            "labels":         self.labels[idx],
        }


class BERTTrainer:
    def __init__(self):
        self.device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = BertTokenizer.from_pretrained(config.MODEL_NAME)
        self.model     = BertForSequenceClassification.from_pretrained(
            config.MODEL_NAME,
            num_labels=config.NUM_LABELS,
            id2label=config.ID2LABEL,
            label2id=config.LABEL2ID,
        ).to(self.device)
        print(f"🖥️  Training on: {self.device}")

    def train(self):
        train_df = pd.read_csv(f"{config.DATA_PROCESSED}train.csv")
        val_df   = pd.read_csv(f"{config.DATA_PROCESSED}val.csv")
        
        train_ds = NewsDataset(train_df, self.tokenizer)
        val_ds   = NewsDataset(val_df,   self.tokenizer)
        
        train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True)
        val_loader   = DataLoader(val_ds,   batch_size=config.BATCH_SIZE)
        
        optimizer  = AdamW(self.model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
        total_steps = len(train_loader) * config.EPOCHS
        scheduler  = get_linear_schedule_with_warmup(optimizer, config.WARMUP_STEPS, total_steps)
        
        best_f1 = 0
        for epoch in range(config.EPOCHS):
            # --- Train ---
            self.model.train()
            total_loss = 0
            for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.EPOCHS}"):
                batch   = {k: v.to(self.device) for k, v in batch.items()}
                outputs = self.model(**batch)
                loss    = outputs.loss
                
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                total_loss += loss.item()
            
            # --- Validate ---
            acc, f1 = self._evaluate(val_loader)
            avg_loss = total_loss / len(train_loader)
            print(f"📊 Epoch {epoch+1} | Loss: {avg_loss:.4f} | Val Acc: {acc:.4f} | Val F1: {f1:.4f}")
            
            if f1 > best_f1:
                best_f1 = f1
                self._save()
                print(f"  💾 New best model saved (F1={f1:.4f})")

    def _evaluate(self, loader):
        self.model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in loader:
                batch   = {k: v.to(self.device) for k, v in batch.items()}
                outputs = self.model(**batch)
                preds   = torch.argmax(outputs.logits, dim=1).cpu().numpy()
                labels  = batch["labels"].cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(labels)
        return (
            accuracy_score(all_labels, all_preds),
            f1_score(all_labels, all_preds, average="weighted"),
        )

    def _save(self):
        os.makedirs(config.MODEL_SAVE_PATH, exist_ok=True)
        self.model.save_pretrained(config.MODEL_SAVE_PATH)
        self.tokenizer.save_pretrained(config.TOKENIZER_PATH)

if __name__ == "__main__":
    trainer = BERTTrainer()
    trainer.train()