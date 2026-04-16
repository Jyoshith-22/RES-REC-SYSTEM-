#  🍽️ Food Recommendation System

A hybrid deep learning-based restaurant recommendation system built on the **Yelp Open Dataset**, combining Sentiment Analysis (BERT), Collaborative Filtering, and Content-Based Filtering to deliver personalised restaurant suggestions.

---

## 📌 Overview

This project implements the paper:
> *"A Hybrid Restaurant Recommendation System Using Sentiment Analysis"*

The system analyses user reviews using BERT, extracts restaurant features via Word2Vec embeddings, and fuses three recommendation signals through NMF + Decision Tree Regression to predict personalised star ratings.

---

## 🏗️ Architecture

```
Raw Reviews (Yelp Dataset)
        │
        ▼
┌─────────────────────────────────────────────┐
│           Preprocessing Pipeline            │
│  Tokenization → Stopword Removal → POS      │
│  Tagging → Lemmatization (NLTK + WordNet)   │
└────────────────────┬────────────────────────┘
                     │
        ┌────────────┼────────────┐
        ▼            ▼            ▼
   ┌─────────┐  ┌─────────┐  ┌──────────┐
   │  BERT   │  │   CF    │  │   CB     │
   │Sentiment│  │Collab   │  │Content   │
   │Analysis │  │Filter   │  │Based     │
   └────┬────┘  └────┬────┘  └────┬─────┘
        │            │            │
        └────────────┼────────────┘
                     ▼
         ┌──────────────────────┐
         │  MinMaxScaler [1,5]  │
         │  NMF (2 components)  │
         │  Decision Tree Reg.  │
         └──────────┬───────────┘
                    ▼
         Top-N Restaurant Recommendations
```

---

## ⚙️ Tech Stack

| Layer | Tools |
|-------|-------|
| Language | Python 3.x |
| Deep Learning | PyTorch, HuggingFace Transformers (BERT) |
| ML / Stats | scikit-learn, scipy, numpy, pandas |
| NLP | NLTK, Gensim (Word2Vec), AFINN, TextBlob, VADER |
| Visualisation | Matplotlib, Seaborn |
| Dataset | Yelp Open Dataset (5,000 restaurant reviews) |

---

## 🔬 Models Evaluated

**Sentiment Analysis**
- AFINN · TextBlob · VADER · BERT ✅ *(best)*

**Collaborative Filtering**
- Cosine Similarity · MSD · Pearson Correlation

**Dimensionality Reduction**
- PCA ✅ *(selected — higher Trustworthiness)* · Isomap

**Hybrid Regression**
- NMF + Decision Tree ✅ · NMF + Random Forest
- NMF + Gradient Boosting · NMF + SVR
- Standalone DTR/RFR/GBR/SVR · Weighted Hybrid

---

## 📊 Key Results

| Model | RMSE |
|-------|------|
| **NMF + Decision Tree Regressor** | **1.1955** ✅ |
| NMF + Random Forest | 1.2340 |
| NMF + Gradient Boosting | 1.2600 |
| Weighted Hybrid (baseline) | 1.4200 |

BERT Sentiment Accuracy: **94.8%** · F1: ~0.94

---

## 🚀 How to Run

```bash
# 1. Clone the repository
git clone https://github.com/your-username/food-recommendation-system.git
cd food-recommendation-system

# 2. Install dependencies
pip install -r requirements.txt

# 3. Place the Yelp dataset
# Download from https://www.yelp.com/dataset
# Place yelp_training_set_flattened.csv in root

# 4. Run the notebook
jupyter notebook FOOD_REC_SYSTEM_MINI_PROJECT.ipynb
```

---

## 📁 Project Structure

```
food-recommendation-system/
├── FOOD_REC_SYSTEM_MINI_PROJECT.ipynb   # Main notebook
├── yelp_training_set_flattened.csv      # Dataset (not included)
├── preprocessed_yelp.csv                # Generated after preprocessing
├── preprocessed_yelp_cb.csv             # After content-based features
├── models/
│   ├── bert_model.pt                    # Saved BERT weights
│   ├── dtr_model.pkl                    # Decision Tree Regressor
│   ├── nmf.pkl                          # NMF model
│   ├── w2v_model.pkl                    # Word2Vec embeddings
│   ├── pca.pkl                          # PCA reducer
│   └── kmeans_final.pkl                 # KMeans clusters
├── outputs/
│   ├── star_distribution.png
│   ├── sentiment_comparison.png
│   ├── hybrid_model_comparison.png
│   └── ...
└── README.md
```

---

## 🧠 Cold Start Handling

New users with no review history are handled gracefully:
- **CF score** → falls back to dataset global mean
- **CB score** → cluster-based, works without user history
- **BERT score** → restaurant-level sentiment, always available

Result: new users receive **popularity-based recommendations** that personalise over time as reviews accumulate.

