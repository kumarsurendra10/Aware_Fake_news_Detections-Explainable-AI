import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    # Model
    MODEL_NAME = "bert-base-uncased"
    MAX_LENGTH = 512
    NUM_LABELS = 2
    
    # Training
    BATCH_SIZE = 16
    EPOCHS = 4
    LEARNING_RATE = 2e-5
    WARMUP_STEPS = 500
    WEIGHT_DECAY = 0.01
    
    # Paths
    DATA_RAW = "data/raw/"
    DATA_PROCESSED = "data/processed/"
    MODEL_SAVE_PATH = "models/bert_finetuned/"
    TOKENIZER_PATH = "models/tokenizer/"
    REPORTS_PATH = "reports/"
    
    # Labels
    LABEL2ID = {"REAL": 0, "FAKE": 1}
    ID2LABEL = {0: "REAL", 1: "FAKE"}
    
    # SHAP
    SHAP_SAMPLES = 100
    
    # Streamlit
    APP_TITLE = "Fake News Detector"
    MAX_TOKENS_DISPLAY = 30

config = Config()