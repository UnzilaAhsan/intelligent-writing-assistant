import streamlit as st
import numpy as np
import textstat
import matplotlib.pyplot as plt

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from reference_texts import reference_documents
from PyPDF2 import PdfReader

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="ScribeAI — Academic Writing Assistant",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =========================================================
# PREMIUM NAVY + SILVER CSS
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500;700&display=swap');

:root {

    --bg-main: #dde3ea;
    --bg-soft: #e9edf2;

    --card-bg: #f9fbfd;

    --navy: #10243f;
    --navy-light: #23456d;

    --silver: #6c7a89;

    --text-dark: #142033;
    --text-muted: #5f6f82;

    --border: #cad3de;

    --shadow1:
        8px 8px 18px rgba(163,177,198,0.45);

    --shadow2:
        -8px -8px 18px rgba(255,255,255,0.75);

    --radius: 18px;
}

/* ========================================================= */
/* MAIN */
/* ========================================================= */

html,
body,
[data-testid="stAppViewContainer"] {

    background: var(--bg-main) !important;

    color: var(--text-dark) !important;

    font-family: 'DM Sans', sans-serif !important;
}

[data-testid="stHeader"] {
    background: transparent !important;
}

#MainMenu,
footer,
[data-testid="stToolbar"] {

    visibility: hidden;
}

.main .block-container {

    max-width: 1200px !important;

    padding: 2rem 3rem 4rem !important;
}

/* ========================================================= */
/* HERO */
/* ========================================================= */

.hero {

    background: linear-gradient(
        145deg,
        #eef2f6,
        #d7dee8
    );

    border-radius: 28px;

    padding: 3.5rem;

    margin-bottom: 2.7rem;

    box-shadow:
        var(--shadow1),
        var(--shadow2);

    position: relative;

    overflow: hidden;
}

.hero::before {

    content: '';

    position: absolute;

    top: -100px;
    right: -100px;

    width: 280px;
    height: 280px;

    border-radius: 50%;

    background: radial-gradient(
        circle,
        rgba(35,69,109,0.12),
        transparent 70%
    );
}

.hero-badge {

    display: inline-block;

    background: rgba(35,69,109,0.08);

    color: var(--navy-light);

    border: 1px solid rgba(35,69,109,0.12);

    padding: 0.45rem 1rem;

    border-radius: 999px;

    font-size: 0.72rem;
    font-weight: 700;

    letter-spacing: 0.12em;

    text-transform: uppercase;

    margin-bottom: 1.4rem;
}

.hero-title {

    font-family: 'Syne', sans-serif;

    font-size: 3.2rem;

    font-weight: 800;

    line-height: 1.1;

    color: var(--navy);

    margin-bottom: 1rem;
}

.hero-title span {
    color: var(--navy-light);
}

.hero-sub {

    color: var(--text-muted);

    font-size: 1rem;

    line-height: 1.9;

    max-width: 700px;

    margin-bottom: 2rem;
}

/* ========================================================= */
/* PILLS */
/* ========================================================= */

.pills {

    display: flex;

    flex-wrap: wrap;

    gap: 0.8rem;
}

.pill {

    background: #edf2f7;

    color: var(--navy);

    padding: 0.5rem 1rem;

    border-radius: 999px;

    font-size: 0.8rem;

    font-weight: 600;

    box-shadow:
        5px 5px 10px rgba(163,177,198,0.35),
        -5px -5px 10px rgba(255,255,255,0.75);
}

/* ========================================================= */
/* TITLES */
/* ========================================================= */

.section-label {

    color: var(--navy-light);

    font-size: 0.74rem;

    font-weight: 700;

    letter-spacing: 0.16em;

    text-transform: uppercase;

    margin-bottom: 0.4rem;
}

.section-title {

    color: var(--navy);

    font-family: 'Syne', sans-serif;

    font-size: 1.5rem;

    font-weight: 700;

    margin-bottom: 1.5rem;
}

.divider {

    border: none;

    border-top: 1px solid #c8d1dc;

    margin: 3rem 0;
}

/* ========================================================= */
/* FILE UPLOADER */
/* ========================================================= */

[data-testid="stFileUploader"] {

    background: #eef2f6 !important;

    border: 2px dashed #bcc8d6 !important;

    border-radius: var(--radius) !important;

    padding: 1rem !important;

    box-shadow:
        var(--shadow1),
        var(--shadow2);
}

/* ========================================================= */
/* TEXT AREA */
/* ========================================================= */

textarea {

    background: white !important;

    color: var(--text-dark) !important;

    border: none !important;

    border-radius: var(--radius) !important;

    padding: 1rem !important;

    line-height: 1.8 !important;

    font-size: 0.96rem !important;

    box-shadow:
        inset 3px 3px 8px rgba(163,177,198,0.25),
        inset -3px -3px 8px rgba(255,255,255,0.85) !important;
}

textarea:focus {

    border: 2px solid #23456d20 !important;

    box-shadow:
        0 0 0 4px rgba(35,69,109,0.08),
        inset 3px 3px 8px rgba(163,177,198,0.25),
        inset -3px -3px 8px rgba(255,255,255,0.85) !important;
}

/* ========================================================= */
/* BUTTON */
/* ========================================================= */

.stButton > button {

    background: linear-gradient(
        145deg,
        #23456d,
        #1a3555
    ) !important;

    color: white !important;

    border: none !important;

    border-radius: 16px !important;

    padding: 0.8rem 1.8rem !important;

    font-family: 'Syne', sans-serif !important;

    font-size: 0.9rem !important;

    font-weight: 700 !important;

    transition: 0.25s ease;

    box-shadow:
        6px 6px 14px rgba(35,69,109,0.25),
        -4px -4px 10px rgba(255,255,255,0.5);
}

.stButton > button:hover {

    transform: translateY(-2px);

    background: linear-gradient(
        145deg,
        #2c5485,
        #1e4068
    ) !important;
}

/* ========================================================= */
/* METRICS */
/* ========================================================= */

[data-testid="metric-container"] {

    background: #eef2f6 !important;

    border-radius: 22px !important;

    padding: 1.5rem !important;

    border: none !important;

    box-shadow:
        var(--shadow1),
        var(--shadow2);
}

[data-testid="metric-container"] label {

    color: var(--text-muted) !important;

    text-transform: uppercase !important;

    letter-spacing: 0.1em !important;

    font-size: 0.72rem !important;

    font-weight: 700 !important;
}

[data-testid="stMetricValue"] {

    color: var(--navy-light) !important;

    font-family: 'Syne', sans-serif !important;

    font-size: 2rem !important;

    font-weight: 800 !important;
}

/* ========================================================= */
/* INSIGHT GRID */
/* ========================================================= */

.insight-grid {

    display: grid;

    grid-template-columns: repeat(2, 1fr);

    gap: 1rem;
}

.insight-item {

    background: #eef2f6;

    border-radius: 20px;

    padding: 1.4rem;

    box-shadow:
        var(--shadow1),
        var(--shadow2);
}

.i-label {

    color: var(--text-muted);

    font-size: 0.74rem;

    text-transform: uppercase;

    letter-spacing: 0.08em;

    font-weight: 700;

    margin-bottom: 0.5rem;
}

.i-val {

    color: var(--navy);

    font-family: 'Syne', sans-serif;

    font-size: 1.5rem;

    font-weight: 700;
}

/* ========================================================= */
/* REFERENCE BOX */
/* ========================================================= */

.ref-box {

    background: #eef2f6;

    border-left: 4px solid var(--navy-light);

    border-radius: 18px;

    padding: 1.4rem;

    line-height: 1.8;

    color: var(--text-muted);

    font-style: italic;

    box-shadow:
        var(--shadow1),
        var(--shadow2);
}

/* ========================================================= */
/* CHAT */
/* ========================================================= */

.chat-box {

    background: #eef2f6;

    border-radius: 24px;

    padding: 2rem;

    box-shadow:
        var(--shadow1),
        var(--shadow2);
}

.gen-box {

    background: white;

    border-left: 5px solid var(--navy-light);

    border-radius: 18px;

    padding: 1.5rem;

    line-height: 1.9;

    color: var(--text-dark);

    margin-top: 1rem;

    box-shadow:
        4px 4px 12px rgba(163,177,198,0.25),
        -3px -3px 10px rgba(255,255,255,0.7);
}

/* ========================================================= */
/* FOOTER */
/* ========================================================= */

.footer {

    text-align: center;

    color: var(--text-muted);

    font-size: 0.8rem;

    margin-top: 4rem;

    padding-top: 2rem;

    border-top: 1px solid #cfd8e3;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# MODEL
# =========================================================

@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_model()

# =========================================================
# HERO
# =========================================================

st.markdown("""
<div class="hero">

<div class="hero-badge">
AI-Powered Academic Analysis
</div>

<div class="hero-title">
Write Smarter.<br>
<span>Publish Confidently.</span>
</div>

<div class="hero-sub">
Analyze academic writing for semantic similarity,
writing quality, readability, and AI-generated
patterns using modern NLP models.
</div>

<div class="pills">
<div class="pill">Semantic Similarity</div>
<div class="pill">Writing Quality</div>
<div class="pill">AI Detection</div>
<div class="pill">PDF Upload</div>
<div class="pill">Visual Analytics</div>
<div class="pill">Paragraph Generator</div>
</div>

</div>
""", unsafe_allow_html=True)

# =========================================================
# INPUT
# =========================================================

st.markdown(
    '<div class="section-label">01 — Input</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-title">Upload or Paste Your Text</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Upload PDF",
    type=["pdf"]
)

pdf_text = ""

if uploaded_file is not None:

    pdf_reader = PdfReader(uploaded_file)

    for page in pdf_reader.pages:

        extracted = page.extract_text()

        if extracted:
            pdf_text += extracted

    st.success("PDF extracted successfully.")

user_text = st.text_area(
    "Academic Text",
    value=pdf_text,
    height=280,
    placeholder="Paste your essay, report, abstract, or research content here..."
)

word_count = len(user_text.split()) if user_text.strip() else 0

st.caption(f"{word_count:,} words")

analyze_clicked = st.button("Analyze Text")

st.markdown('<hr class="divider">', unsafe_allow_html=True)

# =========================================================
# ANALYSIS
# =========================================================

if analyze_clicked:

    if not user_text.strip():

        st.warning("Please enter or upload text first.")

    else:

        with st.spinner("Running semantic analysis..."):

            user_emb = model.encode([user_text])

            ref_embs = model.encode(reference_documents)

            sims = cosine_similarity(
                user_emb,
                ref_embs
            )[0]

            max_sim = np.max(sims)

            sim_pct = round(float(max_sim) * 100, 2)

            best_idx = np.argmax(sims)

            best_ref = reference_documents[best_idx]

        readability = textstat.flesch_reading_ease(user_text)

        grade_level = textstat.flesch_kincaid_grade(user_text)

        quality = max(0, min(100, readability))

        avg_sent_len = textstat.avg_sentence_length(user_text)

        words = user_text.split()

        lex_div = len(set(words)) / len(words) if words else 0

        ai_prob = 0

        if avg_sent_len > 20:
            ai_prob += 30

        if lex_div > 0.6:
            ai_prob += 30

        if readability > 70:
            ai_prob += 20

        ai_prob = min(ai_prob, 95)

        # =========================================================
        # RESULTS
        # =========================================================

        st.markdown(
            '<div class="section-label">02 — Results</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-title">Analysis Summary</div>',
            unsafe_allow_html=True
        )

        c1, c2, c3 = st.columns(3)

        with c1:
            st.metric(
                "Similarity Score",
                f"{sim_pct}%"
            )

        with c2:
            st.metric(
                "Writing Quality",
                f"{round(quality,1)}"
            )

        with c3:
            st.metric(
                "AI Probability",
                f"{ai_prob}%"
            )

        st.markdown("<br>", unsafe_allow_html=True)

        # =========================================================
        # DETAILS
        # =========================================================

        st.markdown(
            '<div class="section-label">03 — Details</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-title">Linguistic Breakdown</div>',
            unsafe_allow_html=True
        )

        st.markdown(f"""
        <div class="insight-grid">

            <div class="insight-item">
                <div class="i-label">
                Flesch Readability
                </div>

                <div class="i-val">
                {round(readability,1)}
                </div>
            </div>

            <div class="insight-item">
                <div class="i-label">
                Grade Level
                </div>

                <div class="i-val">
                {round(grade_level,1)}
                </div>
            </div>

            <div class="insight-item">
                <div class="i-label">
                Avg Sentence Length
                </div>

                <div class="i-val">
                {round(avg_sent_len,1)} words
                </div>
            </div>

            <div class="insight-item">
                <div class="i-label">
                Lexical Diversity
                </div>

                <div class="i-val">
                {round(lex_div,3)}
                </div>
            </div>

        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("### Most Similar Reference")

        st.markdown(
            f'<div class="ref-box">{best_ref}</div>',
            unsafe_allow_html=True
        )

        st.markdown('<hr class="divider">', unsafe_allow_html=True)

        # =========================================================
        # SUGGESTIONS
        # =========================================================

        st.markdown(
            '<div class="section-label">04 — Suggestions</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-title">Improvement Suggestions</div>',
            unsafe_allow_html=True
        )

        flagged = False

        if sim_pct > 50:

            st.warning(
                "High semantic similarity detected. Consider rephrasing key ideas."
            )

            flagged = True

        if quality < 50:

            st.warning(
                "Writing clarity needs improvement. Use shorter sentences."
            )

            flagged = True

        if ai_prob > 60:

            st.warning(
                "AI-generated patterns detected. Add more natural phrasing."
            )

            flagged = True

        if not flagged:

            st.success(
                "Excellent work. Your writing appears natural and original."
            )

        st.markdown('<hr class="divider">', unsafe_allow_html=True)

        # =========================================================
        # VISUALIZATION
        # =========================================================

        st.markdown(
            '<div class="section-label">05 — Visualization</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-title">Score Overview</div>',
            unsafe_allow_html=True
        )

        labels = [
            "Similarity",
            "Quality",
            "AI Probability"
        ]

        values = [
            sim_pct,
            quality,
            ai_prob
        ]

        fig, ax = plt.subplots(figsize=(8,4))

        fig.patch.set_facecolor("#eef2f6")

        ax.set_facecolor("#eef2f6")

        bars = ax.bar(
            labels,
            values,
            color=["#23456d", "#35557d", "#6c7a89"]
        )

        ax.set_ylim(0, 100)

        ax.grid(axis="y", alpha=0.2)

        for bar, val in zip(bars, values):

            ax.text(
                bar.get_x() + bar.get_width()/2,
                bar.get_height() + 2,
                f"{round(val,1)}",
                ha="center"
            )

        st.pyplot(fig)

# =========================================================
# PARAGRAPH GENERATOR
# =========================================================

st.markdown('<hr class="divider">', unsafe_allow_html=True)

st.markdown(
    '<div class="section-label">06 — Academic Assistant</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-title">Paragraph Generator</div>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="chat-box">

Generate well-structured academic paragraphs
for commonly researched topics.

</div>
""", unsafe_allow_html=True)

topics = [

    "History",
    "Artificial Intelligence",
    "Machine Learning",
    "Cybersecurity",
    "Education",
    "Data Science",
    "Deep Learning",
    "Natural Language Processing",
    "Cloud Computing",
    "Research Methodology"
]

selected_topic = st.selectbox(
    "Choose Topic",
    topics
)

generate_clicked = st.button(
    "Generate Paragraph"
)

topic_map = {

    "History":
    "History is the study of past events, civilizations, and societal development over time. It enables scholars to understand political, economic, and cultural transformations that shaped modern societies.",

    "Artificial Intelligence":
    "Artificial Intelligence is a branch of computer science focused on creating systems capable of performing tasks that normally require human intelligence, including reasoning, learning, and decision-making.",

    "Machine Learning":
    "Machine Learning enables computers to learn patterns from data and improve predictions without explicit programming. It is widely used in recommendation systems, fraud detection, and predictive analytics.",

    "Cybersecurity":
    "Cybersecurity focuses on protecting digital systems, networks, and data from unauthorized access and cyber threats using modern security technologies and protocols.",

    "Education":
    "Education plays a fundamental role in societal development by enhancing knowledge, creativity, and analytical thinking skills among learners.",

    "Data Science":
    "Data Science combines programming, statistics, and analytical techniques to extract meaningful insights from large datasets for strategic decision-making.",

    "Deep Learning":
    "Deep Learning uses neural networks with multiple hidden layers to analyze complex patterns in data and has transformed fields such as image recognition and natural language processing.",

    "Natural Language Processing":
    "Natural Language Processing enables machines to understand and generate human language for applications such as chatbots, translation systems, and sentiment analysis.",

    "Cloud Computing":
    "Cloud computing provides scalable computing resources over the internet, enabling organizations to reduce infrastructure costs and improve operational flexibility.",

    "Research Methodology":
    "Research methodology refers to the systematic framework used to conduct scientific investigations through structured data collection and analysis techniques."
}

if generate_clicked:

    paragraph = topic_map.get(
        selected_topic,
        "Academic writing is important in education."
    )

    st.markdown(
        f'<div class="gen-box">{paragraph}</div>',
        unsafe_allow_html=True
    )

# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div class="footer">
ScribeAI · Intelligent Academic Writing Assistant · Powered by NLP & Streamlit
</div>
""", unsafe_allow_html=True)