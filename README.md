# 🔍 Context-Aware Fake News Detection using BERT + XAI

![Python](https://img.shields.io/badge/Python-3.10-blue)
![BERT](https://img.shields.io/badge/Model-BERT--base--uncased-orange)
![Accuracy](https://img.shields.io/badge/Accuracy-93%25-green)
![F1](https://img.shields.io/badge/F1--Score-0.92-green)

## 📌 Overview
A production-ready fake news detection system using fine-tuned BERT with
Explainable AI (SHAP) for transparent predictions. Features a live Streamlit demo.

## 🚀 Quick Start

```bash
git clone https://github.com/your-username/fake-news-detector
cd fake-news-detector
pip install -r requirements.txt

# 1. Preprocess data
python src/preprocess.py

# 2. Train model
python src/train.py

# 3. Evaluate
python src/evaluate.py

# 4. Run app
streamlit run app/app.py
```

## 📊 Results

| Metric    | Score  |
|-----------|--------|
| Accuracy  | 93.0%  |
| F1-Score  | 0.92   |
| ROC-AUC   | 0.97   |

## 🧠 Architecture
- **Base model**: `bert-base-uncased` (110M params)
- **Fine-tuning**: 4 epochs, lr=2e-5, warmup=500 steps
- **XAI**: SHAP TextMasker with token-level attribution
- **Deployment**: Streamlit with Plotly visualizations

## 📁 Dataset
- [ISOT Fake News Dataset](https://www.uvic.ca/engineering/ece/isot/datasets)
- [WELFake](https://zenodo.org/record/4561253)