import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from preprocess import load_and_clean_data
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
import pickle

# ============ FUNCTION 1: Extract Features ============
def extract_features(df):
    """Convert cleaned text to TF-IDF features."""

    print("===== TF-IDF FEATURE EXTRACTION =====")

    # TF-IDF Vectorizer
    tfidf = TfidfVectorizer(max_features=1500, ngram_range=(1,2))
    X = tfidf.fit_transform(df['cleaned_resume'])

    print(f"Feature matrix shape: {X.shape}")
    print(f"Total features (words): {len(tfidf.get_feature_names_out())}")
    print(f"Sample features: {tfidf.get_feature_names_out()[:20]}")

    # Encode categories to numbers
    le = LabelEncoder()
    y = le.fit_transform(df['Category'])

    print(f"\n===== LABEL ENCODING =====")
    print(f"Categories: {list(le.classes_)}")
    print(f"Encoded as numbers: {list(range(len(le.classes_)))}")

    # Save for later use
    with open('data/tfidf.pkl', 'wb') as f:
        pickle.dump(tfidf, f)

    with open('data/label_encoder.pkl', 'wb') as f:
        pickle.dump(le, f)

    print("\nTF-IDF and Label Encoder saved to data/ folder!")

    return X, y, tfidf, le

# ============ RUN ============
if __name__ == "__main__":
    filepath = r"data\Resume.csv\Resume.csv"
    df = load_and_clean_data(filepath)
    X, y, tfidf, le = extract_features(df)
    print("\nFeature extraction completed!")