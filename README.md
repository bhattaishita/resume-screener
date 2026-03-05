# Resume Screener — AI-Powered Job Matching

An end-to-end Machine Learning project that analyzes resumes and matches them against job descriptions using NLP techniques.

## What It Does
- Predicts the **job category** of any resume (24 categories)
- Calculates a **match score** between a resume and job description
- Provides instant feedback on resume strength for a given role

## Tech Stack
- **Python** — core programming language
- **Scikit-learn** — ML model (Logistic Regression)
- **NLTK** — text preprocessing and lemmatization
- **TF-IDF** — feature extraction with n-grams
- **Streamlit** — web application UI
- **Pandas** — data manipulation
- **Git/GitHub** — version control

##  Model Performance
| Model | Accuracy |
|-------|----------|
| Logistic Regression | 65.59% |
| SVM | 63.18% |

Best model: **Logistic Regression with TF-IDF (n-grams)**

##  Project Structure
```
resume-screener/
│
├── data/               # Dataset and saved models
├── notebooks/          # Jupyter notebooks for exploration
├── src/
│   ├── preprocess.py   # Text cleaning and lemmatization
│   ├── features.py     # TF-IDF feature extraction
│   └── model.py        # Model training and evaluation
├── app.py              # Streamlit web application
└── requirements.txt    # Project dependencies
```

## How to Run

### 1. Clone the repository
```bash
git clone https://github.com/bhattaishita/resume-screener.git
cd resume-screener
```

### 2. Create virtual environment
```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Download dataset
Download the resume dataset from Kaggle and place it in the `data/` folder:
https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset

### 5. Train the model
```bash
python src/model.py
```

### 6. Run the app
```bash
streamlit run app.py
```

##  NLP Pipeline
```
Raw Resume Text
      ↓
Lowercase + Remove URLs/Emails
      ↓
Remove Special Characters + Numbers
      ↓
Stopwords Removal
      ↓
Lemmatization (WordNet)
      ↓
TF-IDF Vectorization (1500 features, n-grams)
      ↓
Logistic Regression Model
      ↓
Predicted Category + Match Score
```



