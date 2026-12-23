# Customer Feedback Sentiment Analysis Using Python

## Project Overview
This project analyzes customer reviews and classifies them into three sentiment categories: Positive, Negative, and Neutral using Machine Learning.

The application provides an interactive dashboard built with Streamlit, allowing users to analyze individual reviews and perform bulk sentiment analysis using CSV files.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- TF-IDF Vectorization
- Logistic Regression

## Features
- Interactive sentiment analysis dashboard.
- Single customer review prediction.
- Bulk sentiment analysis through CSV upload.
- Sentiment distribution charts.
- Prediction results in tabular format.
- Downloadable CSV analysis report.

## Dataset
The project uses an Amazon product reviews dataset containing 21,242 cleaned customer reviews.

Sentiment categories:
- Positive
- Negative
- Neutral

## Machine Learning Model
- Text preprocessing
- TF-IDF feature extraction
- Logistic Regression classification
- Model evaluation using accuracy, precision, recall, and F1-score.

## Installation and Execution

### 1. Clone the repository
```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the application
```bash
streamlit run app.py
```

## Project Structure
```text
Sentiment_Analysis/
├── app.py
├── train_model.py
├── sentiment_model.pkl
├── cleaned_amazon_reviews.csv
├── reviews.csv
├── confusion_matrix.png
├── requirements.txt
└── README.md
```

## Expected Output
The application predicts whether a customer review expresses Positive, Negative, or Neutral sentiment and provides visual analytics.

## Author
B.Tech Artificial Intelligence and Data Science Student

## License
This project is developed for educational and internship purposes.