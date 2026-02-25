import pandas as pd
import re
import nltk

nltk.download('stopwords')
nltk.download('punkt')

from nltk.corpus import stopwords

def clean_text(text):
    """Clean and normalize resume text."""
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()

    stop_words = set(stopwords.words('english'))
    words = text.split()
    words = [w for w in words if w not in stop_words]

    return ' '.join(words)

def load_and_clean_data(filepath):
    """Load dataset and clean the resume text."""
    df = pd.read_csv(r"data\Resume.csv\Resume.csv")

    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    print(f"Job categories: {df['Category'].nunique()}")

    # Updated column name to Resume_str
    df['cleaned_resume'] = df['Resume_str'].apply(clean_text)

    print("\nSample cleaned resume:")
    print(df['cleaned_resume'][0][:300])

    return df

if __name__ == "__main__":
    df = load_and_clean_data(r"data/Resume.csv/Resume.csv")
    print("\nData loaded and cleaned successfully!")