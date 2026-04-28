import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
from sentiment_analyzer import SentimentAnalyzer
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "data" / "Reviews.csv"

# Page configuration - Sets up the Streamlit page appearance
st.set_page_config(
    page_title="Amazon Reviews Sentiment Analysis",  # Browser tab title
    page_icon="📊",  # Browser tab icon
    layout="wide",  # Use full width of screen
    initial_sidebar_state="expanded"  # Sidebar starts expanded
)

# Custom CSS with Horizontal Navigation - Styling for the web interface
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .horizontal-nav {
        background-color: #f0f2f6;
        padding: 0.5rem;
        border-radius: 10px;
        margin: 0 auto 2rem auto;
        max-width: 90%;
    }
    .nav-container {
        display: flex;
        justify-content: center;
        gap: 1rem;
    }
    .nav-item {
        padding: 0.5rem 1rem;
        border-radius: 5px;
        cursor: pointer;
        transition: all 0.3s ease;
        text-align: center;
        font-weight: 500;
    }
    .nav-item:hover {
        background-color: #1f77b4;
        color: white;
    }
    .nav-item.active {
        background-color: #1f77b4;
        color: white;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #1f77b4;
    }
    .positive { color: green; font-weight: bold; }  # Style for positive sentiment
    .negative { color: red; font-weight: bold; }    # Style for negative sentiment
    .neutral { color: blue; font-weight: bold; }    # Style for neutral sentiment
</style>
""", unsafe_allow_html=True)

# Initialize sentiment analyzer
# @st.cache_resource decorator caches this function's output
# This means the SentimentAnalyzer object is created once and reused
@st.cache_resource
def get_analyzer():
    return SentimentAnalyzer()  # Creates instance of our custom sentiment analyzer class

analyzer = get_analyzer()  # Store the analyzer object in a variable

# Navigation items - Dictionary mapping display names to section identifiers
NAV_ITEMS = {
    "🏠 Home": "home",                     # Home page
    "📈 Model Training": "training",       # Model training section
    "🔍 Sentiment Analysis": "analysis",   # Text analysis section
    "📊 Results & Visualizations": "visualizations"  # Charts and graphs section
}

def create_horizontal_navigation():
    """Create horizontal navigation bar at the top of the page"""
    st.markdown("""
    <div class="horizontal-nav">
        <div class="nav-container">
    """, unsafe_allow_html=True)
    
    # Create columns for navigation items - one column per navigation button
    cols = st.columns(len(NAV_ITEMS))
    
    # Create a button for each navigation item
    for (label, section), col in zip(NAV_ITEMS.items(), cols):
        with col:
            # Use button to simulate navigation
            if st.button(
                label,  # Button text (e.g., "🏠 Home")
                key=f"nav_{section}",  # Unique key for each button
                use_container_width=True  # Button stretches to fill column
            ):
                st.session_state.current_section = section  # Update current section in session state
                st.rerun()  # Refresh the page to show the new section
    
    st.markdown("""
        </div>
    </div>
    """, unsafe_allow_html=True)

# Main app function - Entry point of the application
def main():
    # Initialize session state for navigation
    # Session state persists across user interactions
    if 'current_section' not in st.session_state:
        st.session_state.current_section = 'home'  # Default to home page
    
    # Main header - Title of the application
    st.markdown('<h1 class="main-header">📊 Amazon Reviews Sentiment Analysis</h1>', unsafe_allow_html=True)
    
    # Horizontal navigation - Display the navigation bar
    create_horizontal_navigation()
    
    # Display the current section based on navigation
    current_section = st.session_state.current_section
    
    # Route to the appropriate function based on the current section
    if current_section == "home":
        show_home()
    elif current_section == "training":
        show_training()
    elif current_section == "analysis":
        show_analysis()
    elif current_section == "visualizations":
        show_visualizations()

def show_home():
    """Display the home page with project information"""
    st.header("Welcome to Sentiment Analysis Dashboard")
    
    # Create two columns for layout
    col1, col2 = st.columns([2, 1])  # First column is twice as wide as second
    
    with col1:
        st.markdown("""
        ### About This Project
        This application demonstrates sentiment analysis on Amazon Fine Food Reviews using four different machine learning algorithms:
        
        - **Naive Bayes** - Classic text classification algorithm
        - **Logistic Regression** - Strong baseline with TF-IDF
        - **Support Vector Machine (SVM)** - Often top performer in text classification
        - **Artificial Neural Network (ANN)** - Multi-layer Perceptron
        
        ### Dataset
        We're using the [Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews) dataset from Kaggle.
        
        ### How to Use
        1. **Model Training**: Train all ML models on the dataset
        2. **Sentiment Analysis**: Analyze custom text with trained models
        3. **Results**: View performance metrics and visualizations
        """)
    
    with col2:
        st.info("""
        **Quick Start Guide:**
        
        1. Go to **Model Training**
        2. Click **Train Models**
        3. Wait for training to complete
        4. Start analyzing sentiments!
        """)
        
        # Check if models are trained - Display status indicator
        if analyzer.is_trained:
            st.success("✅ Models are trained and ready!")
        else:
            st.warning("⚠️ Models not trained yet. Visit Model Training section.")

def show_training():
    """Display the model training page"""
    st.header("Model Training")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Train Machine Learning Models")
        
        # Slider for user to select sample size for training
        sample_size = st.slider("Sample Size", min_value=1000, max_value=20000, value=5000, step=1000)
        
        # Training button - triggers model training process
        if st.button("🚀 Train Models", type="primary"):
            with st.spinner("Training models... This may take a few minutes."):
                try:
                    # Load and preprocess data
                    file_path = DATA_FILE
                    df, df_binary = analyzer.load_and_preprocess_data(file_path, sample_size)
                    
                    if df_binary is None or len(df_binary) == 0:
                        st.error("Failed to load data. Please check the file path.")
                        return
                    
                    # Prepare features (convert text to numerical vectors)
                    X, y = analyzer.prepare_features(df_binary)
                    
                    # Split data into training and testing sets
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, test_size=0.2, random_state=42, stratify=y
                        # test_size=0.2: 20% for testing, 80% for training
                        # random_state=42: Ensures reproducible splits
                        # stratify=y: Maintains same class distribution in train/test
                    )
                    
                    # Train models using the analyzer's method
                    performance = analyzer.train_models(X_train, X_test, y_train, y_test)
                    
                    # Save trained models to disk for later use
                    analyzer.save_models()
                    
                    # Create visualization charts
                    analyzer.create_visualizations(df_binary)
                    
                    st.success("✅ Model training completed successfully!")
                    
                    # Show performance results
                    st.subheader("Model Performance")
                    for model, acc in performance.items():
                        # Display accuracy for each model
                        st.metric(label=model, value=f"{acc:.4f}")
                        
                except Exception as e:
                    st.error(f"Error during training: {str(e)}")
    
    with col2:
        st.subheader("Load Existing Models")
        # Button to load previously saved models
        if st.button("📥 Load Pre-trained Models"):
            with st.spinner("Loading models..."):
                if analyzer.load_models():
                    st.success("✅ Models loaded successfully!")
                else:
                    st.error("❌ No pre-trained models found. Please train models first.")

def show_analysis():
    """Display the sentiment analysis page for real-time predictions"""
    st.header("Real-time Sentiment Analysis")
    
    # Check if models are trained before allowing analysis
    if not analyzer.is_trained:
        st.warning("⚠️ Please train or load models first in the Model Training section.")
        return
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Analyze Your Text")
        
        # Text input - User can enter their own review or choose from samples
        sample_texts = [
            "This product is amazing! I love it!",      # Positive sample
            "Terrible quality, very disappointed.",     # Negative sample
            "It's okay, nothing special.",              # Neutral sample
            "The best purchase I've ever made!",        # Positive sample
            "Waste of money, don't buy it."             # Negative sample
        ]
        
        # Dropdown for sample text selection
        selected_sample = st.selectbox("Or choose a sample text:", [""] + sample_texts)
        
        # Text area for user input
        if selected_sample:
            text_input = st.text_area("Review Text", value=selected_sample, height=150)
        else:
            text_input = st.text_area("Review Text", height=150, placeholder="Enter your product review here...")
        
        # Model selection dropdown
        model_choice = st.selectbox(
            "Select Model",
            ["Logistic Regression", "Naive Bayes", "SVM", "ANN"]
        )
        
        # Analyze button - triggers sentiment prediction
        if st.button("🔍 Analyze Sentiment", type="primary") and text_input.strip():
            with st.spinner("Analyzing sentiment..."):
                # Get prediction and probabilities from analyzer
                prediction, probabilities = analyzer.predict_sentiment(text_input, model_choice)
                
                # Display results
                st.subheader("Analysis Results")
                
                # Prediction with color coding based on sentiment
                if prediction == "Positive":
                    st.markdown(f'<p class="positive">Predicted Sentiment: {prediction} 👍</p>', unsafe_allow_html=True)
                elif prediction == "Negative":
                    st.markdown(f'<p class="negative">Predicted Sentiment: {prediction} 👎</p>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<p class="neutral">Predicted Sentiment: {prediction} 😐</p>', unsafe_allow_html=True)
                
                # Show confidence score for the selected model's prediction
                if 'text_input' in locals() and text_input.strip() and 'prediction' in locals():
                    # Get the confidence score (highest probability among classes)
                    confidence_score = max(probabilities)
                    
                    # Display confidence as a metric
                    st.metric(
                        "Prediction Confidence",
                        f"{confidence_score:.3f}"
                    )
                    
                    # Show all probabilities in a compact way
                    st.write("**Probabilities:**")
                    classes = analyzer.models[model_choice].classes_  # Get class labels from model
                    for cls, prob in zip(classes, probabilities):
                        if cls == "Positive":
                            st.write(f"🟢 {cls}: {prob:.3f}")  # Green for positive
                        elif cls == "Negative":
                            st.write(f"🔴 {cls}: {prob:.3f}")  # Red for negative
                        else:
                            st.write(f"🔵 {cls}: {prob:.3f}")  # Blue for neutral
                
                # Probabilities Graph - Bar chart showing sentiment probabilities
                st.subheader("Sentiment Probabilities Distribution")
                classes = analyzer.models[model_choice].classes_
                
                # Create a bar chart for probabilities using Plotly
                fig = go.Figure(data=[
                    go.Bar(x=classes, y=probabilities, 
                          marker_color=['green' if cls == 'Positive' else 'red' if cls == 'Negative' else 'blue' for cls in classes])
                ])
                fig.update_layout(
                    xaxis_title="Sentiment",
                    yaxis_title="Probability",
                    yaxis=dict(range=[0, 1])  # Set y-axis from 0 to 1 (probability range)
                )
                st.plotly_chart(fig, use_container_width=True)  # Display the chart
    
    with col2:
        st.subheader("Model Information")
        # Show which model is currently selected
        st.info(f"Current Model: **{model_choice if 'model_choice' in locals() else 'Not selected'}**")
        
        # Display model accuracy if available
        if analyzer.model_performance:
            st.metric("Model Accuracy", 
                     f"{analyzer.model_performance.get(model_choice, 0):.4f}" if 'model_choice' in locals() else "N/A")

    # CONFIDENCE SCORES ACROSS ALL MODELS - Compare predictions from all models
    # Note: This button is outside the columns, so it appears below them
    if st.button("🔍 Analyze with All Models") and text_input.strip():
        with st.spinner("Analyzing with all models..."):
            st.subheader("All Models Confidence")
            
            all_results = {}  # Dictionary to store results from all models
            
            # Loop through each model and get predictions
            for model_name in ["Logistic Regression", "Naive Bayes", "SVM", "ANN"]:
                try:
                    pred, probs = analyzer.predict_sentiment(text_input, model_name)
                    confidence = max(probs)  # Get the highest probability (confidence)
                    all_results[model_name] = {
                        'prediction': pred,
                        'confidence': confidence
                    }
                except Exception as e:
                    # Handle any errors during prediction
                    all_results[model_name] = {
                        'prediction': 'Error',
                        'confidence': 0.0
                    }
            
            # Display confidence scores for all models
            for model_name, result in all_results.items():
                confidence_pct = result['confidence'] * 100
                
                # Two-column layout for each model result
                col1, col2 = st.columns([2, 1])
                with col1:
                    st.write(f"**{model_name}**")  # Model name
                with col2:
                    # Display confidence value as a metric
                    st.metric(
                        label="Confidence", 
                        value=f"{result['confidence']:.3f}",
                        label_visibility="collapsed"  # Hide the label
                    )
                
                # Show prediction with color coding
                pred = result['prediction']
                if pred == "Positive":
                    st.markdown(f'<p style="color: green; margin: 0;">Prediction: {pred}</p>', unsafe_allow_html=True)
                elif pred == "Negative":
                    st.markdown(f'<p style="color: red; margin: 0;">Prediction: {pred}</p>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<p style="color: blue; margin: 0;">Prediction: {pred}</p>', unsafe_allow_html=True)
                
                # Progress bar showing confidence level
                st.progress(result['confidence'])
                st.write("---")  # Horizontal line separator

def show_visualizations():
    """Display visualizations and results page"""
    st.header("Results & Visualizations")
    
    # Check if models are trained
    if not analyzer.is_trained:
        st.warning("⚠️ Please train models first to see visualizations.")
        return
    
    # Create two equal columns for visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Model Performance")
        if analyzer.model_performance:
            # Create performance chart using Plotly
            models = list(analyzer.model_performance.keys())  # Get model names
            accuracies = list(analyzer.model_performance.values())  # Get accuracy values
            
            # Create bar chart
            fig = px.bar(x=models, y=accuracies, 
                        labels={'x': 'Models', 'y': 'Accuracy'},
                        title="Model Accuracy Comparison",
                        color=accuracies,  # Color bars based on accuracy value
                        color_continuous_scale='Viridis')  # Color scale
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
            
            # Performance table - Display accuracy values in a table
            perf_df = pd.DataFrame({
                'Model': models,
                'Accuracy': accuracies
            })
            # Format accuracy to 4 decimal places
            st.dataframe(perf_df.style.format({'Accuracy': '{:.4f}'}))
    
    with col2:
        st.subheader("Sentiment Distribution")
        try:
            # Display sentiment distribution image (created during training)
            st.image(str(PROJECT_ROOT / 'sentiment_distribution.png'), use_column_width=True)
        except:
            # If image doesn't exist yet
            st.info("Sentiment distribution chart will appear after training.")
        
        st.subheader("Model Performance Chart")
        try:
            # Display model performance image
            st.image(str(PROJECT_ROOT / 'model_performance.png'), use_column_width=True)
        except:
            st.info("Model performance chart will appear after training.")

# Entry point of the application
# This runs the main function when the script is executed
if __name__ == "__main__":
    main()