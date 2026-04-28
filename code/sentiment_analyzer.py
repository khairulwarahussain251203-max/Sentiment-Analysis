import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import os
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

# Download NLTK resources for natural language processing
# These are used for stopwords removal and tokenization
try:
    nltk.download('stopwords')  # Downloads list of common words to remove (like 'the', 'and', etc.)
    nltk.download('punkt')      # Downloads tokenizer for splitting text into words
except:
    pass  # If download fails, continue without it (might already be downloaded)

class SentimentAnalyzer:
    """
    Main class for sentiment analysis system.
    This class handles everything from data loading to model training and prediction.
    """
    
    def __init__(self):
        """Initialize the sentiment analyzer with default settings"""
        # Resolve project paths so the app works on any machine.
        self.project_root = Path(__file__).resolve().parent.parent
        self.models_dir = self.project_root / 'models'
        self.output_dir = self.project_root

        # TF-IDF Vectorizer: Converts text to numerical features
        # max_features=5000: Only consider top 5000 most important words
        # stop_words='english': Remove common English words that don't add meaning
        self.vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
        
        # Dictionary to store trained machine learning models
        self.models = {}
        
        # Dictionary to store performance metrics for each model
        self.model_performance = {}
        
        # Flag to track if models have been trained
        self.is_trained = False
        
    def load_and_preprocess_data(self, file_path, sample_size=10000):
        """
        Load and preprocess the Amazon reviews dataset
        
        Parameters:
        -----------
        file_path: str
            Path to the CSV file containing the reviews
        sample_size: int, default=10000
            Number of samples to use (for faster processing)
        
        Returns:
        --------
        tuple: (df, df_binary)
            df: Original dataframe with all sentiment classes
            df_binary: Dataframe with only Positive and Negative reviews (no Neutral)
        """
        try:
            # Step 1: Read the CSV file into a pandas DataFrame
            df = pd.read_csv(file_path)
            
            # Step 2: Sample the data if it's too large
            # This speeds up training while maintaining statistical properties
            if len(df) > sample_size:
                df = df.sample(sample_size, random_state=42)  # random_state=42 ensures reproducibility
            
            # Step 3: Create sentiment labels based on review Score (1-5)
            # Score > 3: Positive sentiment
            # Score < 3: Negative sentiment  
            # Score = 3: Neutral sentiment
            df['Sentiment'] = df['Score'].apply(lambda x: 
                'Positive' if x > 3 else 'Negative' if x < 3 else 'Neutral')
            
            # Step 4: Clean the text data in the 'Text' column
            # fillna(''): Replace missing values with empty strings
            # apply(self.clean_text): Apply cleaning function to each text
            df['Cleaned_Text'] = df['Text'].fillna('').apply(self.clean_text)
            
            # Step 5: Remove neutral reviews for binary classification
            # Binary classification (Positive/Negative) is simpler and often more useful
            df_binary = df[df['Sentiment'] != 'Neutral']
            
            return df, df_binary
            
        except Exception as e:
            # Error handling: Print error message and return None values
            print(f"Error loading data: {e}")
            return None, None
    
    def clean_text(self, text):
        """
        Clean and preprocess a single text string
        
        Parameters:
        -----------
        text: str
            The raw text to clean
        
        Returns:
        --------
        str: Cleaned text
        """
        # Check if input is actually a string
        if not isinstance(text, str):
            return ""  # Return empty string for non-string inputs
        
        # Step 1: Convert to lowercase
        # This ensures 'Good' and 'good' are treated as the same word
        text = text.lower()
        
        # Step 2: Remove special characters and digits
        # re.sub() replaces patterns that match the regular expression
        # r'[^a-zA-Z\s]' means "replace anything that is NOT (^) a letter (a-zA-Z) or whitespace (\s)"
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Step 3: Remove extra whitespace
        # text.split(): Splits text into words (by whitespace)
        # ' '.join(): Joins words back with single spaces
        text = ' '.join(text.split())
        
        return text
    
    def prepare_features(self, df):
        """
        Convert cleaned text into numerical features for machine learning
        
        Parameters:
        -----------
        df: pandas DataFrame
            DataFrame containing cleaned text in 'Cleaned_Text' column
        
        Returns:
        --------
        tuple: (X, y)
            X: Feature matrix (numerical representation of text)
            y: Target labels (sentiment categories)
        """
        # Step 1: Convert text to TF-IDF features
        # fit_transform() does two things:
        # 1. Learns the vocabulary from the text (fit)
        # 2. Transforms text to numerical features (transform)
        X = self.vectorizer.fit_transform(df['Cleaned_Text'])
        # Result is a sparse matrix where each row is a document, each column is a word
        
        # Step 2: Get target labels
        y = df['Sentiment']  # This contains 'Positive' or 'Negative' labels
        
        return X, y
    
    def train_models(self, X_train, X_test, y_train, y_test):
        """
        Train multiple machine learning models and evaluate their performance
        
        Parameters:
        -----------
        X_train: Training features
        X_test: Testing features
        y_train: Training labels
        y_test: Testing labels
        
        Returns:
        --------
        dict: Dictionary with model names as keys and accuracy scores as values
        """
        # Step 1: Initialize all machine learning models
        self.models = {
            'Naive Bayes': MultinomialNB(),  # Fast, works well with text data
            
            'Logistic Regression': LogisticRegression(
                random_state=42,  # For reproducibility
                max_iter=1000     # Maximum iterations for convergence
            ),
            
            'SVM': SVC(
                kernel='linear',      # Linear kernel works well for text
                random_state=42,      # For reproducibility
                probability=True      # Enable probability estimates
            ),
            
            'ANN': MLPClassifier(
                hidden_layer_sizes=(100, 50),  # Neural network architecture: 100 neurons then 50 neurons
                random_state=42,               # For reproducibility
                max_iter=1000                  # Maximum training iterations
            )
        }
        
        # Step 2: Train and evaluate each model
        for name, model in self.models.items():
            # Train the model on training data
            model.fit(X_train, y_train)
            
            # Make predictions on test data
            y_pred = model.predict(X_test)
            
            # Calculate accuracy: (correct predictions) / (total predictions)
            accuracy = accuracy_score(y_test, y_pred)
            
            # Store accuracy for this model
            self.model_performance[name] = accuracy
        
        # Update flag to indicate models are trained
        self.is_trained = True
        
        return self.model_performance  # Return performance metrics
    
    def save_models(self, directory=None):
        """
        Save trained models and vectorizer to disk for future use
        
        Parameters:
        -----------
        directory: str, default='models'
            Directory where models will be saved
        """
        # Step 1: Create directory if it doesn't exist
        target_directory = Path(directory) if directory else self.models_dir
        target_directory.mkdir(parents=True, exist_ok=True)
        
        # Step 2: Save the TF-IDF vectorizer
        # The vectorizer is important because it knows the vocabulary
        with open(target_directory / 'vectorizer.pkl', 'wb') as f:
            # pickle.dump() serializes the object and saves it to file
            pickle.dump(self.vectorizer, f)
        
        # Step 3: Save each trained model
        for name, model in self.models.items():
            # Create filename from model name (e.g., "Naive Bayes" -> "naive_bayes_model.pkl")
            filename = f"{name.lower().replace(' ', '_')}_model.pkl"
            
            # Save the model
            with open(target_directory / filename, 'wb') as f:
                pickle.dump(model, f)
    
    def load_models(self, directory=None):
        """
        Load previously saved models and vectorizer from disk
        
        Parameters:
        -----------
        directory: str, default='models'
            Directory where models are saved
        
        Returns:
        --------
        bool: True if loading successful, False otherwise
        """
        try:
            target_directory = Path(directory) if directory else self.models_dir

            # Step 1: Load the TF-IDF vectorizer
            with open(target_directory / 'vectorizer.pkl', 'rb') as f:
                # pickle.load() deserializes the object from file
                self.vectorizer = pickle.load(f)
            
            # Step 2: Load each trained model
            self.models = {}  # Reset models dictionary
            
            # Map model names to their filenames
            model_files = {
                'Naive Bayes': 'naive_bayes_model.pkl',
                'Logistic Regression': 'logistic_regression_model.pkl',
                'SVM': 'svm_model.pkl',
                'ANN': 'ann_model.pkl'
            }
            
            # Load each model from its file
            for name, filename in model_files.items():
                with open(target_directory / filename, 'rb') as f:
                    self.models[name] = pickle.load(f)
            
            # Update flag to indicate models are loaded
            self.is_trained = True
            
            return True  # Loading successful
            
        except FileNotFoundError:
            # Return False if any required file is not found
            return False
    
    def predict_sentiment(self, text, model_name='Logistic Regression'):
        """
        Predict sentiment for a new text using a specified model
        
        Parameters:
        -----------
        text: str
            The text to analyze
        model_name: str, default='Logistic Regression'
            Which trained model to use for prediction
        
        Returns:
        --------
        tuple: (prediction, probability)
            prediction: str - Predicted sentiment ('Positive' or 'Negative')
            probability: array - Probability estimates for each class
        """
        # Step 1: Check if requested model exists
        if model_name not in self.models:
            return "Model not found", []
        
        # Step 2: Clean the input text (same preprocessing as training data)
        cleaned_text = self.clean_text(text)
        
        # Step 3: Convert text to numerical features using the trained vectorizer
        # Note: Use transform() not fit_transform() because we're using the vocabulary learned during training
        text_vectorized = self.vectorizer.transform([cleaned_text])
        # The [cleaned_text] is in a list because transform() expects multiple documents
        
        # Step 4: Make prediction using the selected model
        prediction = self.models[model_name].predict(text_vectorized)[0]
        # [0] gets the prediction for the first (and only) document
        
        # Step 5: Get probability estimates for each class
        probability = self.models[model_name].predict_proba(text_vectorized)[0]
        # Returns array like [0.2, 0.8] meaning 20% Negative, 80% Positive
        
        return prediction, probability
    
    def create_visualizations(self, df, output_directory=None):
        """
        Create and save visualization charts for the dataset and model performance
        
        Parameters:
        -----------
        df: pandas DataFrame
            DataFrame containing the sentiment data
        """
        target_directory = Path(output_directory) if output_directory else self.output_dir
        target_directory.mkdir(parents=True, exist_ok=True)

        # VISUALIZATION 1: Sentiment Distribution Bar Chart
        plt.figure(figsize=(10, 6))  # Create a new figure with specified size
        
        # Count how many reviews are in each sentiment category
        sentiment_counts = df['Sentiment'].value_counts()
        
        # Create bar chart
        plt.bar(sentiment_counts.index, sentiment_counts.values, 
                color=['green', 'red', 'blue'])  # Colors: green=Positive, red=Negative, blue=Neutral
        
        # Add chart labels and title
        plt.title('Distribution of Sentiments')
        plt.xlabel('Sentiment')
        plt.ylabel('Count')
        
        plt.tight_layout()  # Adjust layout to prevent label cutoff
        plt.savefig(target_directory / 'sentiment_distribution.png')  # Save as image file
        plt.close()  # Close the figure to free memory
        
        # VISUALIZATION 2: Model Performance Comparison Bar Chart
        plt.figure(figsize=(10, 6))
        
        # Get model names and their accuracy scores
        models = list(self.model_performance.keys())
        accuracies = list(self.model_performance.values())
        
        # Create bar chart comparing model performances
        plt.bar(models, accuracies, color=['blue', 'green', 'orange', 'red'])
        
        # Add chart labels and title
        plt.title('Model Performance Comparison')
        plt.xlabel('Models')
        plt.ylabel('Accuracy')
        plt.xticks(rotation=45)  # Rotate x-axis labels for readability
        plt.ylim(0, 1)  # Set y-axis limits (accuracy ranges from 0 to 1)
        
        plt.tight_layout()
        plt.savefig(target_directory / 'model_performance.png')  # Save as image file
        plt.close()