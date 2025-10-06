
# Movie Recommender (Streamlit + Scikit-learn)

A simple Movie Recommendation System using **content-based filtering** with TF-IDF + cosine similarity.  
Built with **Python, Pandas, Scikit-learn, and Streamlit**.

## How it works
- Each movie’s genres are converted into text features.
- The model calculates similarity between movies using **cosine similarity**.
- When a user selects a movie, it shows similar ones.

## Run locally
```bash
streamlit run app.py
