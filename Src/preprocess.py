import pandas as pd
import numpy as np
import re
import os
from sklearn.model_selection import train_test_split
from transformers import BertTokenizer
from config import config

class DataPreprocessor:
    def __init__(self):
        self.tokenizer = BertTokenizer.from_pretrained(config.MODEL_NAME)

    def clean_text(self, text: str) -> str:
        """Basic text cleaning."""
        if not isinstance(text, str):
            return ""
        text = text.lower()
        text = re.sub(r'http\S+|www\S+', '', text)       # Remove URLs
        text = re.sub(r'[^a-z0-9\s.,!?]', '', text)      # Keep basic chars
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def load_and_merge(self) -> pd.DataFrame:
        """Load ISOT dataset (True.csv + Fake.csv)."""
        true_df = pd.read_csv(os.path.join(config.DATA_RAW, "True.csv"))
        fake_df = pd.read_csv(os.path.join(config.DATA_RAW, "Fake.csv"))
        
        true_df["label"] = 0   # REAL
        fake_df["label"] = 1   # FAKE
        
        df = pd.concat([true_df, fake_df], ignore_index=True)
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # Shuffle
        return df

    def preprocess(self) -> dict:
        df = self.load_and_merge()
        
        # Combine title + text for context
        df["text"] = df["title"].fillna("") + " " + df["text"].fillna("")
        df["text"] = df["text"].apply(self.clean_text)
        df = df[["text", "label"]].dropna()
        
        # Split
        train, temp = train_test_split(df, test_size=0.2, random_state=42, stratify=df["label"])
        val, test   = train_test_split(temp, test_size=0.5, random_state=42, stratify=temp["label"])
        
        # Save splits
        os.makedirs(config.DATA_PROCESSED, exist_ok=True)
        train.to_csv(f"{config.DATA_PROCESSED}train.csv", index=False)
        val.to_csv(f"{config.DATA_PROCESSED}val.csv", index=False)
        test.to_csv(f"{config.DATA_PROCESSED}test.csv", index=False)
        
        print(f"✅ Train: {len(train)} | Val: {len(val)} | Test: {len(test)}")
        return {"train": train, "val": val, "test": test}

    def tokenize(self, texts: list) -> dict:
        return self.tokenizer(
            texts,
            max_length=config.MAX_LENGTH,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

if __name__ == "__main__":
    preprocessor = DataPreprocessor()
    splits = preprocessor.preprocess()