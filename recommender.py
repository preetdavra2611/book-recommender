# recommender.py
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def load_data():
    # We'll use a clean subset for speed
    books_url = "https://raw.githubusercontent.com/nicholasgasior/book-recommender/main/data/books.csv"
    
    # Fallback: create sample data if URL fails
    books = pd.DataFrame({
        'isbn': ['0195153448','0002005018','0060973129','0374157065','0393045218'],
        'title': ['Classical Mythology','Clara Callan','Decision in Normandy','Flu','The Mummies of Urumchi'],
        'author': ['Mark Morford','Richard Bruce Wright','Carlo D\'Este','Gina Kolata','E. J. W. Barber'],
        'year': [2002, 2001, 1991, 1999, 1999],
        'publisher': ['Oxford','Harper','HarperCollins','Farrar','Norton'],
        'image_url': [''] * 5
    })
    return books

def get_recommendations(book_title, books, num_recommendations=5):
    # Content-based on title similarity (same logic as Project 3!)
    from sklearn.feature_extraction.text import TfidfVectorizer
    
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(books['title'].fillna(''))
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    
    indices = pd.Series(books.index, index=books['title']).drop_duplicates()
    
    if book_title not in indices:
        return pd.DataFrame()
    
    idx = indices[book_title]
    sim_scores = sorted(list(enumerate(cosine_sim[idx])), key=lambda x: x[1], reverse=True)[1:num_recommendations+1]
    book_indices = [i[0] for i in sim_scores]
    
    return books.iloc[book_indices][['title', 'author', 'year']]