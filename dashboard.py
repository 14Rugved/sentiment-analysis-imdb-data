"""
Interactive Dashboard for Movie Sentiment Analysis
Run with: streamlit run dashboard.py
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import nltk
from nltk.corpus import movie_reviews
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import re
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from collections import Counter
import time

# Page configuration
st.set_page_config(
    page_title="Movie Sentiment Analysis Dashboard",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better visibility
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
        color: #fafafa;
    }
    .stMetric {
        background-color: #262730;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
        border: 1px solid #3d3d3d;
    }
    .stMetric label {
        color: #fafafa !important;
        font-size: 16px !important;
        font-weight: 600 !important;
    }
    .stMetric [data-testid="stMetricValue"] {
        font-size: 32px !important;
        font-weight: bold !important;
        color: #00d4ff !important;
    }
    .stMetric [data-testid="stMetricDelta"] {
        color: #00ff88 !important;
    }
    h1, h2, h3 {
        color: #00d4ff !important;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #262730;
        padding: 8px;
        border-radius: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #1e1e1e;
        color: #fafafa;
        border-radius: 6px;
        padding: 8px 16px;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background-color: #00d4ff;
        color: #000;
    }
    .stExpander {
        background-color: #262730;
        border: 1px solid #3d3d3d;
        border-radius: 8px;
    }
    div[data-testid="stMarkdownContainer"] p {
        color: #fafafa;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
    st.session_state.df = None

def load_nltk_data():
    """Download required NLTK data"""
    try:
        nltk.download('movie_reviews', quiet=True)
        nltk.download('punkt', quiet=True)
        nltk.download('stopwords', quiet=True)
        nltk.download('punkt_tab', quiet=True)
        return True
    except Exception as e:
        st.error(f"Error loading NLTK data: {e}")
        return False

@st.cache_data(show_spinner=False)
def load_and_process_data(use_custom=False, file_path=None):
    """Load and process movie reviews"""
    try:
        if use_custom and file_path is not None:
            # Read uploaded file
            df = pd.read_csv(file_path)
            
            # Check for required columns
            if 'review' not in df.columns:
                st.error("CSV must contain 'review' column")
                return None
            
            # Map sentiment if present
            if 'sentiment' in df.columns:
                df['label'] = df['sentiment'].map({'positive': 1, 'negative': 0})
            
            # Limit to first 5000 for performance
            if len(df) > 5000:
                df = df.head(5000)
                st.warning("Dataset limited to 5000 reviews for performance")
        else:
            # Load NLTK dataset
            reviews = []
            for fileid in movie_reviews.fileids():
                category = movie_reviews.categories(fileid)[0]
                text = movie_reviews.raw(fileid)
                reviews.append({
                    'review': text,
                    'label': 1 if category == 'pos' else 0,
                    'movie_id': fileid.split('/')[0]
                })
            df = pd.DataFrame(reviews)
        
        # Perform sentiment analysis
        vader = SentimentIntensityAnalyzer()
        stop_words = set(stopwords.words('english'))
        
        def preprocess(text):
            try:
                text = str(text).lower()
                text = re.sub(r'[^a-zA-Z\s]', '', text)
                tokens = word_tokenize(text)
                tokens = [t for t in tokens if t not in stop_words and len(t) > 2]
                return ' '.join(tokens)
            except:
                return ""
        
        # Clean reviews
        df['cleaned_review'] = df['review'].apply(preprocess)
        
        # VADER sentiment scores
        def get_vader_scores(text):
            try:
                return vader.polarity_scores(str(text))
            except:
                return {'neg': 0, 'neu': 1, 'pos': 0, 'compound': 0}
        
        sentiment_scores = df['review'].apply(get_vader_scores)
        df['vader_neg'] = sentiment_scores.apply(lambda x: x['neg'])
        df['vader_neu'] = sentiment_scores.apply(lambda x: x['neu'])
        df['vader_pos'] = sentiment_scores.apply(lambda x: x['pos'])
        df['vader_compound'] = sentiment_scores.apply(lambda x: x['compound'])
        
        # Classify sentiment
        def classify_sentiment(score):
            if score >= 0.05:
                return 'Positive'
            elif score <= -0.05:
                return 'Negative'
            else:
                return 'Neutral'
        
        df['predicted_sentiment'] = df['vader_compound'].apply(classify_sentiment)
        df['confidence'] = df['vader_compound'].abs()
        df['review_length'] = df['review'].str.len()
        df['word_count'] = df['review'].str.split().str.len()
        
        return df
    
    except Exception as e:
        st.error(f"Error processing data: {e}")
        return None

def create_sentiment_distribution_chart(df):
    """Create sentiment distribution pie chart"""
    sentiment_counts = df['predicted_sentiment'].value_counts()
    
    colors = ['#00ff88', '#ff4444', '#888888']
    
    fig = go.Figure(data=[go.Pie(
        labels=sentiment_counts.index,
        values=sentiment_counts.values,
        hole=0.5,
        marker=dict(colors=colors, line=dict(color='#1e1e1e', width=2)),
        textfont=dict(size=16, color='white'),
        pull=[0.05, 0.05, 0]
    )])
    
    fig.update_layout(
        title=dict(text="Sentiment Distribution", font=dict(size=20, color='#00d4ff')),
        height=450,
        showlegend=True,
        paper_bgcolor='#262730',
        plot_bgcolor='#262730',
        font=dict(color='white'),
        legend=dict(font=dict(size=14))
    )
    
    return fig

def create_compound_score_histogram(df):
    """Create compound score distribution"""
    fig = px.histogram(
        df, 
        x='vader_compound',
        nbins=50,
        title='Distribution of Sentiment Scores',
        color='predicted_sentiment',
        color_discrete_map={'Positive': '#00ff88', 'Negative': '#ff4444', 'Neutral': '#888888'}
    )
    
    fig.update_layout(
        height=450,
        paper_bgcolor='#262730',
        plot_bgcolor='#262730',
        font=dict(color='white'),
        title=dict(font=dict(size=20, color='#00d4ff')),
        xaxis=dict(gridcolor='#3d3d3d', title=dict(font=dict(size=14))),
        yaxis=dict(gridcolor='#3d3d3d', title=dict(font=dict(size=14)))
    )
    
    return fig

def create_sentiment_breakdown(df):
    """Create stacked bar chart of sentiment components"""
    avg_scores = df.groupby('predicted_sentiment')[['vader_pos', 'vader_neu', 'vader_neg']].mean()
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        name='Positive',
        x=avg_scores.index,
        y=avg_scores['vader_pos'],
        marker_color='#00ff88'
    ))
    
    fig.add_trace(go.Bar(
        name='Neutral',
        x=avg_scores.index,
        y=avg_scores['vader_neu'],
        marker_color='#888888'
    ))
    
    fig.add_trace(go.Bar(
        name='Negative',
        x=avg_scores.index,
        y=avg_scores['vader_neg'],
        marker_color='#ff4444'
    ))
    
    fig.update_layout(
        barmode='stack',
        title=dict(text='Average Sentiment Component Breakdown', font=dict(size=20, color='#00d4ff')),
        height=450,
        xaxis_title='Predicted Sentiment',
        yaxis_title='Score',
        paper_bgcolor='#262730',
        plot_bgcolor='#262730',
        font=dict(color='white'),
        xaxis=dict(gridcolor='#3d3d3d'),
        yaxis=dict(gridcolor='#3d3d3d')
    )
    
    return fig

def create_word_count_vs_sentiment(df):
    """Scatter plot of word count vs sentiment"""
    sample_size = min(500, len(df))
    sample_df = df.sample(sample_size)
    
    fig = px.scatter(
        sample_df,
        x='word_count',
        y='vader_compound',
        color='predicted_sentiment',
        title='Word Count vs Sentiment Score',
        color_discrete_map={'Positive': '#00ff88', 'Negative': '#ff4444', 'Neutral': '#888888'},
        opacity=0.7
    )
    
    fig.update_layout(
        height=450,
        paper_bgcolor='#262730',
        plot_bgcolor='#262730',
        font=dict(color='white'),
        title=dict(font=dict(size=20, color='#00d4ff')),
        xaxis=dict(gridcolor='#3d3d3d', title=dict(font=dict(size=14))),
        yaxis=dict(gridcolor='#3d3d3d', title=dict(font=dict(size=14)))
    )
    
    return fig

def get_top_words(df, sentiment, top_n=15):
    """Get most common words for a sentiment"""
    reviews = df[df['predicted_sentiment'] == sentiment]['cleaned_review']
    all_words = ' '.join(reviews).split()
    word_freq = Counter(all_words).most_common(top_n)
    return pd.DataFrame(word_freq, columns=['Word', 'Frequency'])

# Main App
def main():
    # Header
    st.markdown("<h1 style='text-align: center; color: #00d4ff;'>🎬 Movie Review Sentiment Analysis Dashboard</h1>", unsafe_allow_html=True)
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Load NLTK data
        with st.spinner("Loading NLTK data..."):
            if load_nltk_data():
                st.success("✅ NLTK data loaded")
            else:
                st.error("❌ Failed to load NLTK data")
        
        st.markdown("---")
        
        # Dataset selection
        data_source = st.radio(
            "Select Data Source:",
            ["NLTK Movie Reviews (Built-in)", "Upload Custom Dataset"],
            index=0
        )
        
        uploaded_file = None
        file_path = None
        
        if data_source == "Upload Custom Dataset":
            uploaded_file = st.file_uploader("Upload CSV file", type=['csv'])
            if uploaded_file is not None:
                # Save uploaded file temporarily
                import tempfile
                with tempfile.NamedTemporaryFile(delete=False, suffix='.csv') as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    file_path = tmp_file.name
            st.info("📝 Expected columns: 'review' and optionally 'sentiment'")
        
        st.markdown("---")
        
        if st.button("🚀 Load & Analyze Data", type="primary", use_container_width=True):
            with st.spinner("🔄 Processing data... This may take a minute..."):
                use_custom = data_source == "Upload Custom Dataset"
                result_df = load_and_process_data(use_custom, file_path)
                
                if result_df is not None:
                    st.session_state.df = result_df
                    st.session_state.data_loaded = True
                    st.success("✅ Data loaded successfully!")
                    time.sleep(0.5)
                    st.rerun()
                else:
                    st.error("❌ Failed to load data")
        
        if st.session_state.data_loaded:
            st.markdown("---")
            st.markdown("### 📊 Dataset Info")
            st.metric("Total Reviews", f"{len(st.session_state.df):,}")
            
            # Download results
            if st.button("💾 Download Results", use_container_width=True):
                csv = st.session_state.df.to_csv(index=False)
                st.download_button(
                    label="📥 Download CSV",
                    data=csv,
                    file_name="sentiment_results.csv",
                    mime="text/csv",
                    use_container_width=True
                )
    
    # Main content
    if not st.session_state.data_loaded:
        # Welcome screen
        col1, col2, col3 = st.columns([1, 2, 1])
        
        with col2:
            st.markdown("""
            <div style='text-align: center; padding: 40px; background-color: #262730; border-radius: 10px; margin-top: 50px;'>
                <h2 style='color: #00d4ff;'>👋 Welcome!</h2>
                <p style='font-size: 18px; color: #fafafa;'>Get started by loading your data from the sidebar</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Features
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            <div style='background-color: #262730; padding: 20px; border-radius: 10px; height: 200px;'>
                <h3 style='color: #00ff88;'>📊 Sentiment Analysis</h3>
                <p>Advanced VADER-based sentiment classification with positive, negative, and neutral categories</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div style='background-color: #262730; padding: 20px; border-radius: 10px; height: 200px;'>
                <h3 style='color: #00d4ff;'>🎯 Recommendations</h3>
                <p>Content-based filtering to find similar reviews using TF-IDF and cosine similarity</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div style='background-color: #262730; padding: 20px; border-radius: 10px; height: 200px;'>
                <h3 style='color: #ff4444;'>📈 Visualizations</h3>
                <p>Interactive charts and graphs to explore sentiment patterns and trends</p>
            </div>
            """, unsafe_allow_html=True)
        
        return
    
    df = st.session_state.df
    
    # Key Metrics Row
    st.markdown("### 📈 Key Metrics")
    col1, col2, col3, col4 = st.columns(4)
    
    positive_count = len(df[df['predicted_sentiment'] == 'Positive'])
    negative_count = len(df[df['predicted_sentiment'] == 'Negative'])
    neutral_count = len(df[df['predicted_sentiment'] == 'Neutral'])
    total = len(df)
    
    with col1:
        positive_pct = (positive_count / total) * 100
        st.metric(
            label="✅ Positive Reviews", 
            value=f"{positive_pct:.1f}%",
            delta=f"{positive_count:,} reviews"
        )
    
    with col2:
        negative_pct = (negative_count / total) * 100
        st.metric(
            label="❌ Negative Reviews", 
            value=f"{negative_pct:.1f}%",
            delta=f"{negative_count:,} reviews"
        )
    
    with col3:
        avg_compound = df['vader_compound'].mean()
        st.metric(
            label="📊 Avg Sentiment Score", 
            value=f"{avg_compound:.3f}",
            delta="Positive" if avg_compound > 0 else "Negative"
        )
    
    with col4:
        neutral_pct = (neutral_count / total) * 100
        st.metric(
            label="⚪ Neutral Reviews", 
            value=f"{neutral_pct:.1f}%",
            delta=f"{neutral_count:,} reviews"
        )
    
    st.markdown("---")
    
    # Tabs for different sections
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Overview", "🔍 Detailed Analysis", "💬 Sample Reviews", "🎯 Recommendations", "📝 Custom Analysis"
    ])
    
    with tab1:
        st.markdown("## Sentiment Overview")
        
        col1, col2 = st.columns(2)
        
        with col1:
            try:
                fig1 = create_sentiment_distribution_chart(df)
                st.plotly_chart(fig1, use_container_width=True, key="pie_chart")
            except Exception as e:
                st.error(f"Error creating pie chart: {e}")
        
        with col2:
            try:
                fig2 = create_compound_score_histogram(df)
                st.plotly_chart(fig2, use_container_width=True, key="histogram")
            except Exception as e:
                st.error(f"Error creating histogram: {e}")
        
        col3, col4 = st.columns(2)
        
        with col3:
            try:
                fig3 = create_sentiment_breakdown(df)
                st.plotly_chart(fig3, use_container_width=True, key="breakdown")
            except Exception as e:
                st.error(f"Error creating breakdown: {e}")
        
        with col4:
            try:
                fig4 = create_word_count_vs_sentiment(df)
                st.plotly_chart(fig4, use_container_width=True, key="scatter")
            except Exception as e:
                st.error(f"Error creating scatter: {e}")
    
    with tab2:
        st.markdown("## Detailed Sentiment Analysis")
        
        # Word frequency analysis
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("### 🟢 Positive Words")
            try:
                pos_words = get_top_words(df, 'Positive')
                fig = px.bar(
                    pos_words, 
                    x='Frequency', 
                    y='Word', 
                    orientation='h', 
                    color_discrete_sequence=['#00ff88']
                )
                fig.update_layout(
                    paper_bgcolor='#262730',
                    plot_bgcolor='#262730',
                    font=dict(color='white'),
                    height=500,
                    xaxis=dict(gridcolor='#3d3d3d'),
                    yaxis=dict(gridcolor='#3d3d3d')
                )
                st.plotly_chart(fig, use_container_width=True, key="pos_words")
            except Exception as e:
                st.error(f"Error: {e}")
        
        with col2:
            st.markdown("### 🔴 Negative Words")
            try:
                neg_words = get_top_words(df, 'Negative')
                fig = px.bar(
                    neg_words, 
                    x='Frequency', 
                    y='Word', 
                    orientation='h', 
                    color_discrete_sequence=['#ff4444']
                )
                fig.update_layout(
                    paper_bgcolor='#262730',
                    plot_bgcolor='#262730',
                    font=dict(color='white'),
                    height=500,
                    xaxis=dict(gridcolor='#3d3d3d'),
                    yaxis=dict(gridcolor='#3d3d3d')
                )
                st.plotly_chart(fig, use_container_width=True, key="neg_words")
            except Exception as e:
                st.error(f"Error: {e}")
        
        with col3:
            st.markdown("### ⚪ Neutral Words")
            try:
                neu_words = get_top_words(df, 'Neutral')
                fig = px.bar(
                    neu_words, 
                    x='Frequency', 
                    y='Word', 
                    orientation='h', 
                    color_discrete_sequence=['#888888']
                )
                fig.update_layout(
                    paper_bgcolor='#262730',
                    plot_bgcolor='#262730',
                    font=dict(color='white'),
                    height=500,
                    xaxis=dict(gridcolor='#3d3d3d'),
                    yaxis=dict(gridcolor='#3d3d3d')
                )
                st.plotly_chart(fig, use_container_width=True, key="neu_words")
            except Exception as e:
                st.error(f"Error: {e}")
    
    with tab3:
        st.markdown("## Sample Reviews")
        
        sentiment_filter = st.selectbox("Filter by Sentiment:", ["All", "Positive", "Negative", "Neutral"])
        
        if sentiment_filter == "All":
            filtered_df = df
        else:
            filtered_df = df[df['predicted_sentiment'] == sentiment_filter]
        
        st.info(f"📊 Showing {min(10, len(filtered_df))} of {len(filtered_df)} reviews")
        
        # Display sample reviews
        for idx, row in filtered_df.head(10).iterrows():
            sentiment_emoji = {'Positive': '🟢', 'Negative': '🔴', 'Neutral': '⚪'}
            emoji = sentiment_emoji.get(row['predicted_sentiment'], '⚪')
            
            with st.expander(f"{emoji} Review #{idx} - Score: {row['vader_compound']:.3f}"):
                st.write(row['review'][:800] + ("..." if len(row['review']) > 800 else ""))
                
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Positive", f"{row['vader_pos']:.2f}")
                col2.metric("Neutral", f"{row['vader_neu']:.2f}")
                col3.metric("Negative", f"{row['vader_neg']:.2f}")
                col4.metric("Word Count", f"{row['word_count']}")
    
    with tab4:
        st.markdown("## Content Recommendations")
        
        st.info("🔍 Find similar reviews based on content similarity using TF-IDF")
        
        review_idx = st.number_input(
            "Enter review index:", 
            min_value=0, 
            max_value=len(df)-1, 
            value=0,
            help="Select a review to find similar ones"
        )
        
        if st.button("🎯 Get Recommendations", type="primary"):
            with st.spinner("Calculating similarities..."):
                try:
                    # Build TF-IDF matrix
                    vectorizer = TfidfVectorizer(max_features=500, max_df=0.8, min_df=2)
                    tfidf_matrix = vectorizer.fit_transform(df['cleaned_review'])
                    
                    # Calculate similarity
                    cosine_sim = cosine_similarity(tfidf_matrix[review_idx], tfidf_matrix)
                    similar_indices = cosine_sim[0].argsort()[-6:-1][::-1]
                    
                    st.markdown("### 📄 Original Review:")
                    st.markdown(f"""
                    <div style='background-color: #262730; padding: 20px; border-radius: 10px; border-left: 4px solid #00d4ff;'>
                        <p style='color: #fafafa;'>{df.iloc[review_idx]['review'][:400]}...</p>
                        <p><strong>Sentiment:</strong> {df.iloc[review_idx]['predicted_sentiment']} | 
                        <strong>Score:</strong> {df.iloc[review_idx]['vader_compound']:.3f}</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    st.markdown("### 🎯 Similar Reviews:")
                    
                    for i, idx in enumerate(similar_indices, 1):
                        similarity_score = cosine_sim[0][idx]
                        sentiment_color = {'Positive': '#00ff88', 'Negative': '#ff4444', 'Neutral': '#888888'}
                        color = sentiment_color.get(df.iloc[idx]['predicted_sentiment'], '#888888')
                        
                        with st.expander(f"Recommendation {i} - Similarity: {similarity_score:.3f}"):
                            st.markdown(f"""
                            <div style='border-left: 4px solid {color}; padding-left: 15px;'>
                                <p style='color: #fafafa;'>{df.iloc[idx]['review'][:400]}...</p>
                                <p><strong>Sentiment:</strong> {df.iloc[idx]['predicted_sentiment']} | 
                                <strong>Score:</strong> {df.iloc[idx]['vader_compound']:.3f}</p>
                            </div>
                            """, unsafe_allow_html=True)
                
                except Exception as e:
                    st.error(f"Error calculating recommendations: {e}")
    
    with tab5:
        st.markdown("## Analyze Custom Review")
        
        st.info("✍️ Enter your own movie review to analyze its sentiment")
        
        custom_review = st.text_area(
            "Enter a movie review:", 
            height=150,
            placeholder="Type or paste a movie review here..."
        )
        
        if st.button("🔍 Analyze Sentiment", type="primary") and custom_review:
            with st.spinner("Analyzing..."):
                try:
                    vader = SentimentIntensityAnalyzer()
                    scores = vader.polarity_scores(custom_review)
                    
                    compound = scores['compound']
                    if compound >= 0.05:
                        sentiment = 'Positive'
                        color = '#00ff88'
                        emoji = '🟢'
                    elif compound <= -0.05:
                        sentiment = 'Negative'
                        color = '#ff4444'
                        emoji = '🔴'
                    else:
                        sentiment = 'Neutral'
                        color = '#888888'
                        emoji = '⚪'
                    
                    st.markdown(f"""
                    <div style='background-color: #262730; padding: 30px; border-radius: 10px; text-align: center; border: 3px solid {color};'>
                        <h2 style='color: {color};'>{emoji} Sentiment: {sentiment}</h2>
                        <h3 style='color: #00d4ff;'>Compound Score: {compound:.3f}</h3>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    st.markdown("<br>", unsafe_allow_html=True)
                    
                    col1, col2, col3 = st.columns(3)
                    col1.metric("😊 Positive", f"{scores['pos']:.3f}")
                    col2.metric("😐 Neutral", f"{scores['neu']:.3f}")
                    col3.metric("😞 Negative", f"{scores['neg']:.3f}")
                
                except Exception as e:
                    st.error(f"Error analyzing review: {e}")

if __name__ == "__main__":
    main()