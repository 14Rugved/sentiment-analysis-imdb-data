"""
Complete Movie Review Sentiment Analysis System
Author: Your Name
Date: 2025
"""

import pandas as pd
import numpy as np
import nltk
from nltk.corpus import movie_reviews
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
print("Downloading NLTK data...")
nltk.download('movie_reviews', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)

class MovieSentimentAnalyzer:
    """Main class for movie sentiment analysis and recommendations"""
    
    def __init__(self):
        self.vader = SentimentIntensityAnalyzer()
        self.stop_words = set(stopwords.words('english'))
        self.df = None
        self.tfidf_matrix = None
        self.vectorizer = None
        
    def load_nltk_dataset(self):
        """Load built-in NLTK movie reviews dataset"""
        print("Loading NLTK movie reviews dataset...")
        reviews = []
        
        for fileid in movie_reviews.fileids():
            category = movie_reviews.categories(fileid)[0]
            text = movie_reviews.raw(fileid)
            reviews.append({
                'review': text,
                'label': 1 if category == 'pos' else 0,
                'movie_id': fileid.split('/')[0]
            })
        
        self.df = pd.DataFrame(reviews)
        print(f"Loaded {len(self.df)} reviews")
        return self.df
    
    def load_custom_dataset(self, filepath):
        """Load custom CSV dataset (IMDb format)"""
        print(f"Loading custom dataset from {filepath}...")
        try:
            self.df = pd.read_csv(filepath)
            # Assuming columns: 'review' and 'sentiment'
            if 'sentiment' in self.df.columns:
                self.df['label'] = self.df['sentiment'].map({'positive': 1, 'negative': 0})
            print(f"Loaded {len(self.df)} reviews")
            return self.df
        except Exception as e:
            print(f"Error loading dataset: {e}")
            print("Falling back to NLTK dataset...")
            return self.load_nltk_dataset()
    
    def preprocess_text(self, text):
        """Clean and preprocess text"""
        # Convert to lowercase
        text = text.lower()
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        # Tokenize
        tokens = word_tokenize(text)
        # Remove stopwords
        tokens = [t for t in tokens if t not in self.stop_words and len(t) > 2]
        return ' '.join(tokens)
    
    def analyze_sentiment_vader(self, text):
        """Perform VADER sentiment analysis"""
        scores = self.vader.polarity_scores(text)
        return scores
    
    def classify_sentiment(self, compound_score):
        """Classify sentiment based on compound score"""
        if compound_score >= 0.05:
            return 'Positive'
        elif compound_score <= -0.05:
            return 'Negative'
        else:
            return 'Neutral'
    
    def perform_full_analysis(self):
        """Perform complete sentiment analysis on dataset"""
        print("\nPerforming sentiment analysis...")
        
        # Preprocess reviews
        print("Preprocessing text...")
        self.df['cleaned_review'] = self.df['review'].apply(self.preprocess_text)
        
        # VADER sentiment analysis
        print("Running VADER sentiment analysis...")
        sentiment_scores = self.df['review'].apply(self.analyze_sentiment_vader)
        
        self.df['vader_neg'] = sentiment_scores.apply(lambda x: x['neg'])
        self.df['vader_neu'] = sentiment_scores.apply(lambda x: x['neu'])
        self.df['vader_pos'] = sentiment_scores.apply(lambda x: x['pos'])
        self.df['vader_compound'] = sentiment_scores.apply(lambda x: x['compound'])
        
        # Classify sentiment
        self.df['predicted_sentiment'] = self.df['vader_compound'].apply(self.classify_sentiment)
        
        # Calculate confidence
        self.df['confidence'] = self.df['vader_compound'].abs()
        
        print("Analysis complete!")
        return self.df
    
    def get_sentiment_statistics(self):
        """Get overall sentiment statistics"""
        stats = {
            'total_reviews': len(self.df),
            'positive_count': len(self.df[self.df['predicted_sentiment'] == 'Positive']),
            'negative_count': len(self.df[self.df['predicted_sentiment'] == 'Negative']),
            'neutral_count': len(self.df[self.df['predicted_sentiment'] == 'Neutral']),
            'avg_compound_score': self.df['vader_compound'].mean(),
            'positive_percentage': (len(self.df[self.df['predicted_sentiment'] == 'Positive']) / len(self.df)) * 100,
            'negative_percentage': (len(self.df[self.df['predicted_sentiment'] == 'Negative']) / len(self.df)) * 100,
            'neutral_percentage': (len(self.df[self.df['predicted_sentiment'] == 'Neutral']) / len(self.df)) * 100
        }
        return stats
    
    def build_recommendation_system(self):
        """Build content-based recommendation system using TF-IDF"""
        print("\nBuilding recommendation system...")
        
        # Create TF-IDF matrix
        self.vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))
        self.tfidf_matrix = self.vectorizer.fit_transform(self.df['cleaned_review'])
        
        print("Recommendation system ready!")
        return self.tfidf_matrix
    
    def get_recommendations(self, review_index, top_n=5):
        """Get similar reviews based on content"""
        if self.tfidf_matrix is None:
            self.build_recommendation_system()
        
        # Calculate cosine similarity
        cosine_sim = cosine_similarity(self.tfidf_matrix[review_index], self.tfidf_matrix)
        
        # Get top similar reviews
        similar_indices = cosine_sim[0].argsort()[-top_n-1:-1][::-1]
        
        recommendations = []
        for idx in similar_indices:
            recommendations.append({
                'index': idx,
                'similarity_score': cosine_sim[0][idx],
                'sentiment': self.df.iloc[idx]['predicted_sentiment'],
                'compound_score': self.df.iloc[idx]['vader_compound'],
                'review_snippet': self.df.iloc[idx]['review'][:200] + '...'
            })
        
        return recommendations
    
    def get_top_positive_reviews(self, n=10):
        """Get top positive reviews"""
        return self.df.nlargest(n, 'vader_compound')[['review', 'vader_compound', 'predicted_sentiment']]
    
    def get_top_negative_reviews(self, n=10):
        """Get top negative reviews"""
        return self.df.nsmallest(n, 'vader_compound')[['review', 'vader_compound', 'predicted_sentiment']]
    
    def export_results(self, filename='sentiment_results.csv'):
        """Export results to CSV"""
        output_cols = ['review', 'predicted_sentiment', 'vader_compound', 
                      'vader_pos', 'vader_neg', 'vader_neu', 'confidence']
        self.df[output_cols].to_csv(filename, index=False)
        print(f"\nResults exported to {filename}")


# Main execution
if __name__ == "__main__":
    print("="*60)
    print("Movie Review Sentiment Analysis System")
    print("="*60)
    
    # Initialize analyzer
    analyzer = MovieSentimentAnalyzer()
    
    # Load dataset (try custom first, fallback to NLTK)
    # Option 1: Use NLTK built-in dataset
    # df = analyzer.load_nltk_dataset()
    
    # Option 2: Use custom dataset (uncomment and provide path)
    df = analyzer.load_custom_dataset('data/IMDB Dataset.csv')
    
    # Perform analysis
    results = analyzer.perform_full_analysis()
    
    # Display statistics
    print("\n" + "="*60)
    print("SENTIMENT ANALYSIS RESULTS")
    print("="*60)
    
    stats = analyzer.get_sentiment_statistics()
    print(f"\nTotal Reviews: {stats['total_reviews']}")
    print(f"Positive: {stats['positive_count']} ({stats['positive_percentage']:.1f}%)")
    print(f"Negative: {stats['negative_count']} ({stats['negative_percentage']:.1f}%)")
    print(f"Neutral: {stats['neutral_count']} ({stats['neutral_percentage']:.1f}%)")
    print(f"Average Compound Score: {stats['avg_compound_score']:.3f}")
    
    # Build recommendation system
    analyzer.build_recommendation_system()
    
    # Get sample recommendations
    print("\n" + "="*60)
    print("SAMPLE RECOMMENDATIONS (Similar to Review #0)")
    print("="*60)
    recommendations = analyzer.get_recommendations(0, top_n=5)
    for i, rec in enumerate(recommendations, 1):
        print(f"\n{i}. Similarity: {rec['similarity_score']:.3f}")
        print(f"   Sentiment: {rec['sentiment']} (Score: {rec['compound_score']:.3f})")
        print(f"   Snippet: {rec['review_snippet'][:150]}...")
    
    # Display top reviews
    print("\n" + "="*60)
    print("TOP 3 POSITIVE REVIEWS")
    print("="*60)
    top_positive = analyzer.get_top_positive_reviews(3)
    for idx, row in top_positive.iterrows():
        print(f"\nScore: {row['vader_compound']:.3f}")
        print(f"Review: {row['review'][:200]}...")
    
    print("\n" + "="*60)
    print("TOP 3 NEGATIVE REVIEWS")
    print("="*60)
    top_negative = analyzer.get_top_negative_reviews(3)
    for idx, row in top_negative.iterrows():
        print(f"\nScore: {row['vader_compound']:.3f}")
        print(f"Review: {row['review'][:200]}...")
    
    # Export results
    analyzer.export_results('movie_sentiment_results.csv')
    
    print("\n" + "="*60)
    print("Analysis Complete! Results saved to 'movie_sentiment_results.csv'")
    print("Run 'streamlit run dashboard.py' to view the interactive dashboard")
    print("="*60)