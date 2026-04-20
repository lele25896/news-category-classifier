# News Category Classifier

Multi-class text classification on the [HuffPost News Category Dataset](https://www.kaggle.com/datasets/rmisra/news-category-dataset) (~210k articles, 10 categories).  
Compares a TF-IDF + Logistic Regression baseline against a fine-tuned **DistilBERT** model.

**[Try the live demo on HuggingFace Spaces](https://lele25896-ners-category-classifier.hf.space)** | **[Pre-trained model on HuggingFace Hub](https://huggingface.co/lele25896/news-category-classifier)**

---

## Results

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|
| TF-IDF + LogReg | 0.802 | 0.747 | 0.793 |
| **DistilBERT** | **0.875** | **0.842** | **0.872** |

DistilBERT improves Macro F1 by **+9.5 pp** over the baseline, with consistent gains across all 10 categories — including the hardest ones (`HEALTHY LIVING`, `BUSINESS`).

---

## Categories

`POLITICS` · `WELLNESS` · `ENTERTAINMENT` · `TRAVEL` · `STYLE & BEAUTY` · `PARENTING` · `HEALTHY LIVING` · `QUEER VOICES` · `FOOD & DRINK` · `BUSINESS`

---

## Stack

- **Python 3.10**
- `transformers` · `torch` · `scikit-learn` · `pandas` · `gradio`

---

## Project Structure

```
news_classifier.ipynb        # Main notebook
News_Category_Dataset_v3.json
best_distilbert/             # Best checkpoint (by val loss)
distilbert_news_classifier/  # Final saved model
space/
  app.py                     # Gradio app for HuggingFace Spaces
  requirements.txt
eda.png                      # Category distribution + headline length
cm_baseline.png              # Confusion matrix — TF-IDF + LogReg
cm_distilbert.png            # Confusion matrix — DistilBERT
loss_curves.png              # Training curves
comparison.png               # Baseline vs DistilBERT bar chart
```

---

## How to Run

**1. Install dependencies**
```bash
pip install transformers torch scikit-learn pandas matplotlib tqdm gradio
```

**2. Download the dataset**  
Download `News_Category_Dataset_v3.json` from [Kaggle](https://www.kaggle.com/datasets/rmisra/news-category-dataset) and place it in the project folder.

**3. Run the notebook**  
Open `news_classifier.ipynb` and run all cells.  
A GPU is recommended but not required (CPU training is slower).

**4. Load the pre-trained model** (no training needed)
```python
from transformers import pipeline

clf = pipeline("text-classification", model="lele25896/news-category-classifier")
clf("Scientists discover new species in the Amazon rainforest")
```

---

## Approach

1. **EDA** — category distribution and headline length analysis
2. **Baseline** — TF-IDF (unigrams + bigrams, 30k features) + Logistic Regression
3. **DistilBERT fine-tuning** — `distilbert-base-uncased` with a linear classification head, 3 epochs, linear LR schedule with warmup, best-checkpoint saving by validation loss
4. **Input** — `headline + short_description` concatenated (128 tokens max)
5. **Evaluation** — classification report, confusion matrix, and side-by-side comparison chart
