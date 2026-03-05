import pandas as pd
import re
import nltk

nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')        # needed for lemmatization
nltk.download('averaged_perceptron_tagger')  # needed for pos tagging

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet

# ============ HELPER: Get POS tag for lemmatizer ============
def get_wordnet_pos(word):
    """Map POS tag to lemmatizer format."""
    tag = nltk.pos_tag([word])[0][1][0].upper()
    tag_map = {
        'J': wordnet.ADJ,
        'V': wordnet.VERB,
        'N': wordnet.NOUN,
        'R': wordnet.ADV
    }
    return tag_map.get(tag, wordnet.NOUN)

# ============ FUNCTION 1: Clean Text ============
def clean_text(text):
    """Clean, remove stopwords and lemmatize resume text."""
    # Lowercase
    text = str(text).lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)
    
    # Remove emails
    text = re.sub(r'\S+@\S+', '', text)
    
    # Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    words = text.split()
    words = [w for w in words if w not in stop_words]

    # Lemmatization
    lemmatizer = WordNetLemmatizer()
    words = [lemmatizer.lemmatize(w, get_wordnet_pos(w)) for w in words]

    return ' '.join(words)

# ============ FUNCTION 2: Load and Clean ============
def load_and_clean_data(filepath):
    """Load dataset and clean the resume text."""
    df = pd.read_csv(filepath)
    df['cleaned_resume'] = df['Resume_str'].apply(clean_text)
    return df

# ============ FUNCTION 3: Explore Data ============
def explore_data(filepath):
    """Explore and understand the dataset."""
    df = pd.read_csv(filepath)

    print("===== DATASET SHAPE =====")
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")

    print("\n===== COLUMN NAMES =====")
    print(df.columns.tolist())

    print("\n===== FIRST 5 ROWS =====")
    print(df[['ID', 'Resume_str', 'Category']].head())

    print("\n===== JOB CATEGORIES & COUNT =====")
    print(df['Category'].value_counts())

    print("\n===== SAMPLE RAW RESUME =====")
    print(df['Resume_str'][0][:500])

    print("\n===== SAMPLE CLEANED RESUME (with lemmatization) =====")
    df['cleaned_resume'] = df['Resume_str'].apply(clean_text)
    print(df['cleaned_resume'][0][:500])

    print("\n===== MISSING VALUES =====")
    print(df.isnull().sum())

# ============ RUN ============
if __name__ == "__main__":
    filepath = r"data\Resume.csv\Resume.csv"
    explore_data(filepath)