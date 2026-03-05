import streamlit as st
import pickle
import sys
import os
sys.path.append('src')

from preprocess import clean_text
from sklearn.metrics.pairwise import cosine_similarity

# ============ LOAD SAVED MODELS ============
@st.cache_resource
def load_models():
    with open('data/model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('data/tfidf.pkl', 'rb') as f:
        tfidf = pickle.load(f)
    with open('data/label_encoder.pkl', 'rb') as f:
        le = pickle.load(f)
    return model, tfidf, le

model, tfidf, le = load_models()

# ============ PAGE CONFIG ============
st.set_page_config(
    page_title="Resume Screener",
    page_icon=" ",
    layout="wide"
)

# ============ TITLE ============
st.title(" AI Resume Screener")
st.markdown("Paste a resume and job description to get a **match score** and **predicted job category**.")
st.divider()

# ============ INPUT SECTION ============
col1, col2 = st.columns(2)

with col1:
    st.subheader("Resume")
    resume_text = st.text_area(
        "Paste resume text here",
        height=300,
        placeholder="Paste the candidate's resume here..."
    )

with col2:
    st.subheader("Job Description")
    job_text = st.text_area(
        "Paste job description here",
        height=300,
        placeholder="Paste the job description here..."
    )

st.divider()

# ============ ANALYZE BUTTON ============
if st.button("Analyze Resume", use_container_width=True):

    if not resume_text or not job_text:
        st.warning("Please paste both a resume and a job description!")

    else:
        with st.spinner("Analyzing..."):

            # Clean texts
            cleaned_resume = clean_text(resume_text)
            cleaned_job = clean_text(job_text)

            # Predict job category
            resume_vector = tfidf.transform([cleaned_resume])
            predicted_num = model.predict(resume_vector)[0]
            predicted_category = le.inverse_transform([predicted_num])[0]

            # Calculate match score
            job_vector = tfidf.transform([cleaned_job])
            similarity = cosine_similarity(resume_vector, job_vector)[0][0]
            match_score = round(similarity * 100, 2)

            # ============ RESULTS ============
            st.subheader(" Results")

            col3, col4 = st.columns(2)

            with col3:
                st.metric(
                    label=" Predicted Job Category",
                    value=predicted_category
                )

            with col4:
                st.metric(
                    label=" Resume Match Score",
                    value=f"{match_score}%"
                )

            # Match feedback
            st.divider()
            if match_score >= 30:
                st.success(f" Strong Match! This resume aligns well with the job description.")
            elif match_score >= 15:
                st.warning(f"Moderate Match. Some alignment but could be improved.")
            else:
                st.error(f" Weak Match. This resume does not align well with the job description.")

            # Show cleaned resume preview
            with st.expander("See cleaned resume text"):
                st.write(cleaned_resume)