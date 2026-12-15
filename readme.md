# Multi-Document Summarization System

A full-stack multi-document extractive summarization web application built with **Python (Flask)**, **PyTorch / Hugging Face Transformers**, **MySQL**, and an **HTML/CSS chatbot UI**. It combines **BERTSum**, **TextRank**, and **Maximal Marginal Relevance (MMR)** into a unified scoring formula, evaluates output quality with **ROUGE-1 / ROUGE-2 / ROUGE-L**, and stores complex domain keywords with WordNet definitions temporarily in MySQL for tabular display.

---

## Architecture & Core Formulas

### 1. Greedy Oracle Label Generation (`oracle_labels.py`)
Following **Liu & Lapata (2019)**, $(D, G)$ pairs from **CNN/DailyMail** are converted into sentence-level binary labels $y_i \in \{0, 1\}$ via greedy search maximizing the mean of ROUGE-1 and ROUGE-2 F1 scores:

$$s^* = \arg\max_{s_i \notin S_{\text{oracle}}} \text{ROUGE}(S_{\text{oracle}} \cup \{s_i\}, G)$$

### 2. BERTSum Fine-Tuning (`bertsum_model.py`, `train_cnn_dm.py`)
Each sentence representation $\mathbf{h}_i$ is passed through a linear classifier with sigmoid activation:

$$P_{\text{BERT}}(s_i) = \sigma(\mathbf{w}^T \mathbf{h}_i + b)$$

The upper BERT encoder layers and $(\mathbf{w}, b)$ are fine-tuned by minimizing Binary Cross-Entropy (BCE) loss:

$$\mathcal{L} = -\sum_{i=1}^{N} \Big[ y_i \log P_{\text{BERT}}(s_i) + (1 - y_i)\log\big(1 - P_{\text{BERT}}(s_i)\big) \Big]$$

### 3. Unified Summarization Formula (`summarizer_engine.py`)
All three algorithms are condensed into a two-step pipeline:
- **Combined Relevance:** $R(s_i) = \alpha \cdot P_{\text{BERT}}(s_i) + (1 - \alpha) \cdot \text{TextRank}(s_i)$
- **MMR Redundancy Reduction:**

$$s^* = \arg\max_{s_i \notin S} \Big[ \lambda \cdot R(s_i) - (1 - \lambda) \cdot \max_{s_j \in S} \text{Sim}(s_i, s_j) \Big]$$

### 4. Complex-Word Glossary (`db.py`)
Extracts specialized, longer words from the generated summary weighted by TF-IDF and WordNet sense specificity, saves them temporarily in MySQL (`temp_keywords`) per `session_id`, and appends them as a table beneath the chat summary.

---

## Project Structure

```text
multidoc_summarizer/
├── app.py                  # Flask server, /summarize, /extract-files, /clear
├── summarizer_engine.py    # Unified (BERTSum + TextRank + MMR) & keyword extractor
├── bertsum_model.py        # PyTorch BERTSumExtractive model & BCE training
├── oracle_labels.py        # Greedy ROUGE-1/2 oracle label generator
├── train_cnn_dm.py         # Fine-tuning script on CNN/DailyMail
├── evaluator.py            # ROUGE-1, ROUGE-2, ROUGE-L, compression & latency
├── benchmark.py            # Benchmark script for the unified model
├── ablation_compare.py     # Side-by-side ablation & rouge_comparison.png generator
├── db.py                   # MySQL connection & temporary keyword storage
├── templates/
│   └── index.html          # Chatbot frontend (multi-file .txt/.pdf/.docx upload)
└── static/
    └── style.css           # Chatbot & glossary table styling
```

---

## Setup & Installation

### 1. Python Environment
```bash
python -m venv venv
venv\Scripts\activate
pip install flask mysql-connector-python nltk scikit-learn networkx rouge-score torch transformers datasets tqdm pypdf python-docx matplotlib
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('wordnet')"
```

### 2. MySQL Database (`MySQL84`)
Run in MySQL Workbench or CLI:
```sql
CREATE DATABASE IF NOT EXISTS summarizer_db;
USE summarizer_db;

CREATE TABLE IF NOT EXISTS temp_keywords (
    id INT AUTO_INCREMENT PRIMARY KEY,
    session_id VARCHAR(64) NOT NULL,
    word VARCHAR(100) NOT NULL,
    meaning TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_session (session_id)
);
```
Update your MySQL credentials in `db.py` (`get_connection()`).

---

## Usage

1. **Fine-tune BERTSum on CNN/DailyMail** (generates `bertsum_checkpoint.pt`):
   ```bash
   python train_cnn_dm.py
   ```
2. **Run Ablation & ROUGE Evaluation** (generates `rouge_comparison.png`):
   ```bash
   python ablation_compare.py
   ```
3. **Launch the Chatbot Web App**:
   ```bash
   python app.py
   ```
   Open `http://127.0.0.1:5000` in your browser, upload multiple `.txt`, `.pdf`, or `.docx` files (or paste text separated by `===`), and optionally paste a reference summary to view live ROUGE-1, ROUGE-2, and ROUGE-L scores.
