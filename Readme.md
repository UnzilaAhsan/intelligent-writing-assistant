## Project Overview
# Project Title

# Intelligent Academic Writing Assistant

# Project Description

The Intelligent Academic Writing Assistant is an AI-powered application that helps students analyze academic text. The system uses Machine Learning and NLP techniques to:

- Detect semantic similarity
- Evaluate writing quality
- Estimate AI-generated text probability
- Provide suggestions for improving academic writing

The project is implemented using Python, Streamlit, and transformer-based embedding models.
---


# Project Architecture
Architecture Style

# Layered Architecture

# Layers
1. Presentation Layer

Technology: Streamlit

Responsibilities:
- User input
- Displaying results
- Interface interaction

2. Application Logic Layer
Technology: Python

Responsibilities:
- Processing text
- Calling ML functions
- Managing outputs

3. ML Processing Layer

Technologies:
- SentenceTransformer
- Scikit-learn
- Textstat

Responsibilities:
- Embedding generation
- Similarity computation
- Readability analysis
- AI probability estimation

---

# Main Features

## Initial Features

- Semantic similarity detection
- Writing quality analysis
- AI-generated probability estimation
- Suggestion generation
- Streamlit web interface

---

# Newly Added Features

The following enhancements were added later to improve the project:

## 1. PDF Upload Support
Users can upload PDF files directly for analysis.

## 2. Visualization Charts
Bar charts display:
- Similarity score
- Writing quality
- AI probability

## 3. Academic Helper Chatbot
A small academic assistant generates short academic-style paragraphs on user-provided topics.

---

# Technologies Used

- Python
- Streamlit
- Sentence Transformers
- Scikit-learn
- Textstat
- Matplotlib

---

# Machine Learning Models Used
# 1 SentenceTransformer Model

Model Used: all-MiniLM-L6-v2

Purpose:

Convert text into embeddings (vectors)
Capture semantic meaning of text

How it works:

Input text is passed into transformer model
Model converts text into numerical vector
Vectors are compared using cosine similarity

Output: Similarity Score (%)

# 2 Cosine Similarity

Purpose: Measure similarity between embeddings.

Range:

1 = highly similar
0 = not similar

Used for:

Semantic similarity detection

# 3 Writing Quality Analysis

Library Used: Textstat

Metrics:

Flesch Reading Ease
Grade Level
Sentence Complexity

Purpose: Evaluate readability and clarity.

# 4 AI-Generated Probability Estimation

Features Used:

Average sentence length
Lexical diversity
Readability score

Purpose: Estimate whether text resembles AI-generated content.

Current approach: Feature-based heuristic logic.

Future improvement: Train classification model using labeled datasets.

---

## Dataset Information
Similarity Dataset

# Source:
- Small curated academic sentence dataset

# Future datasets:
- PAN plagiarism dataset
- Quora Question Pairs
- Academic corpora