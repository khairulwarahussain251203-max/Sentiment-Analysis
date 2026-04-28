# Sentiment Analysis GUI Project

An end-to-end sentiment analysis application that classifies Amazon food reviews into positive and negative sentiment using multiple machine learning models. The project includes data preprocessing, model training, comparative evaluation, and an interactive Streamlit dashboard for real-time predictions.

## Features

- Clean and preprocess review text from raw CSV data.
- Train and compare four classifiers:
  - Naive Bayes
  - Logistic Regression
  - Support Vector Machine (SVM)
  - Artificial Neural Network (MLP)
- Generate sentiment and model-performance visualizations.
- Perform interactive single-text sentiment prediction in a GUI.
- Compare confidence across all trained models.

## Project Structure

```text
Sentiment_Analysis_GUI_Project/
|-- code/
|   |-- app.py
|   |-- sentiment_analyzer.py
|-- data/
|   |-- Reviews.csv
|-- models/
|   |-- *.pkl (generated after training)
|-- requirements.txt
|-- README.md
```

## Tech Stack

- Python
- pandas, numpy
- scikit-learn
- nltk
- matplotlib, seaborn, plotly
- Streamlit

## Setup

1. Clone the repository:

```bash
git clone <your-repo-url>
cd Sentiment_Analysis_GUI_Project
```

2. Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

From the project root:

```bash
streamlit run code/app.py
```

Then open the local URL shown in the terminal (usually `http://localhost:8501`).

## How It Works

1. **Load Dataset**: Reads `data/Reviews.csv`.
2. **Preprocess**:
   - maps review score to sentiment:
     - score > 3 -> Positive
     - score < 3 -> Negative
     - score = 3 -> Neutral
   - removes non-letters and extra spaces.
3. **Vectorization**: Converts cleaned text to TF-IDF features.
4. **Training**: Splits train/test data and trains 4 models.
5. **Evaluation**: Computes accuracy and displays visual comparisons.
6. **Inference**: Predicts sentiment and confidence for custom input text.

## Output Artifacts

- `models/vectorizer.pkl`
- `models/naive_bayes_model.pkl`
- `models/logistic_regression_model.pkl`
- `models/svm_model.pkl`
- `models/ann_model.pkl`
- `sentiment_distribution.png`
- `model_performance.png`

## Usage Tips

- Start with **Model Training** after launching the app.
- Use a moderate sample size first for faster iteration.
- After training, use **Sentiment Analysis** to test custom text.
- Use **Analyze with All Models** for model-by-model confidence comparison.

## Future Improvements

- Add precision/recall/F1 and confusion matrix visualizations in the UI.
- Add model persistence metadata (training time, sample size, timestamp).
- Add lightweight API endpoints for integration with other applications.
- Add automated tests for preprocessing and prediction methods.

## License

This project is intended for educational and portfolio use.
