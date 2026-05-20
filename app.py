import streamlit as st
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import textstat
from reference_texts import reference_documents

# Load ML Embedding Model
@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_model()

# Streamlit UI
st.title("Intelligent Academic Writing Assistant ML Demo")

st.write("""
This demo showcases:
- Transformer-based text embeddings
- Semantic similarity detection
- Writing quality scoring
- AI-generated probability estimation
""")

user_text = st.text_area("Paste your academic text here:", height=250)

if st.button("Analyze Text"):

    if user_text.strip() == "":
        st.warning("Please enter text to analyze.")
    else:

        # 1. Semantic Similarity Detection
        user_embedding = model.encode([user_text])
        reference_embeddings = model.encode(reference_documents)

        similarities = cosine_similarity(user_embedding, reference_embeddings)[0]
        max_similarity = np.max(similarities)
        similarity_percentage = round(float(max_similarity) * 100, 2)

        most_similar_index = np.argmax(similarities)
        most_similar_text = reference_documents[most_similar_index]

        # 2️. Writing Quality Score
        readability_score = textstat.flesch_reading_ease(user_text)
        grade_level = textstat.flesch_kincaid_grade(user_text)

        # Normalize readability to 0–100 range
        quality_score = max(0, min(100, readability_score))

        # 3. AI-Generated Probability Estimation
        # (Feature-based ML-style logic)
        avg_sentence_length = textstat.avg_sentence_length(user_text)
        lexical_diversity = len(set(user_text.split())) / len(user_text.split())

        ai_probability = 0

        if avg_sentence_length > 20:
            ai_probability += 30
        if lexical_diversity > 0.6:
            ai_probability += 30
        if readability_score > 70:
            ai_probability += 20

        ai_probability = min(ai_probability, 95)

        # Display Results
        st.subheader("Analysis Results")

        col1, col2, col3 = st.columns(3)

        col1.metric("Similarity Score (%)", similarity_percentage)
        col2.metric("Writing Quality Score", round(quality_score, 2))
        col3.metric("AI Probability (%)", ai_probability)

        # Show Detailed Insights
        st.subheader("Detailed Insights")

        st.write("**Most Similar Reference Text:**")
        st.info(most_similar_text)

        st.write(f"**Readability Score:** {round(readability_score,2)}")
        st.write(f"**Estimated Grade Level:** {round(grade_level,2)}")
        st.write(f"**Average Sentence Length:** {round(avg_sentence_length,2)} words")
        st.write(f"**Lexical Diversity:** {round(lexical_diversity,2)}")

        # Suggestions Section
        st.subheader("Suggestions")

        if similarity_percentage > 50:
            st.warning("High semantic similarity detected. Consider paraphrasing or adding original analysis.")

        if quality_score < 50:
            st.warning("Writing clarity can be improved. Try shortening complex sentences.")

        if ai_probability > 60:
            st.warning("Text structure resembles AI-generated patterns. Add personal tone or critical perspective.")

        if similarity_percentage <= 50 and quality_score >= 50:
            st.success("Your text shows reasonable originality and clarity.")