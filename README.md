# Movie Review Sentiment Analysis

A machine learning project that predicts whether a movie review is **positive** or **negative** using Natural Language Processing (NLP).

**Live app:** Coming soon | **Dataset:** [IMDB Movie Reviews Dataset (Kaggle)](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)

## Problem

Movie reviews help people understand others' opinions about films. Manually reading thousands of reviews takes time.

This project classifies movie reviews as positive or negative using machine learning.

## Data

- 50,000 movie reviews with 2 columns: `review` and `sentiment`
- Two sentiment classes: positive and negative
- Removed duplicate reviews before training
- Used an 80:20 train-test split to evaluate the models

## What I did

1. Explored the data: sentiment counts, review length and common words
2. Cleaned the text: lowercase conversion, HTML tag removal and removal of numbers and symbols
3. Converted text into numerical features using TF-IDF
4. Trained 3 models: Naive Bayes, Logistic Regression and Linear SVM
5. Evaluated the models using Accuracy, Precision, Recall and F1-score
6. Saved the best model and TF-IDF vectorizer for future predictions

## Charts

![Sentiment distribution](images/01_sentiment_count.png)

![Review length distribution](images/02_review_length.png)

![Positive and negative review comparison](images/03_review_comparison.png)

## Results

| Model | Precision | Recall | F1-score | Accuracy |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.893 | 0.893 | 0.893 | 0.893 |
| Linear SVM | 0.886 | 0.886 | 0.886 | 0.886 |
| Naive Bayes | 0.863 | 0.863 | 0.863 | 0.863 |

*Note: These are macro-averaged scores from the notebook's test-set evaluation, rounded to three decimal places.*

**Best model:** Logistic Regression, because it achieved the highest F1-score and accuracy among the three tested models.

![Model performance comparison](images/04_model_scores.png)

![Confusion matrix](images/05_confusion_matrix.png)

## My findings

- The dataset contains both positive and negative movie reviews.
- Text cleaning and TF-IDF help convert reviews into features that machine learning models can understand.
- Logistic Regression performed better than Linear SVM and Naive Bayes on the test data.
- The best model achieved an F1-score of 0.893 and an accuracy of 89.3%.
- Example predictions correctly classified the sample positive and negative reviews used in the notebook.

## App

A web application can be added to allow users to enter a movie review and receive a positive or negative sentiment prediction.

**App status:** Coming soon.

## How to run

1. Clone or download this repository.
2. Install the required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib jupyter
```

3. Download the [IMDB Dataset](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) and place `IMDB Dataset.csv` in your project folder.
4. Update the dataset path in the notebook to match your local file location.
5. Open and run the notebook:

```bash
jupyter notebook
```

6. Run the cells in `MovieReviewSentimentAnalysis.ipynb` from top to bottom to clean the data, train the models, evaluate performance and test new reviews.

## Files

- `MovieReviewSentimentAnalysis.ipynb` – complete code for data exploration, text cleaning, TF-IDF, model training and evaluation
- `movie_sentiment_model.pk1` – saved Logistic Regression model
- `movie_tfidf.pk1` – saved TF-IDF vectorizer
- `IMDB Dataset.csv` – dataset downloaded from Kaggle
- `images/` – charts and confusion matrix (add the exported images here)
- `app.py` – optional future web application

## Tools

Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, TF-IDF, Jupyter Notebook, GitHub

*Built by Pallavi.S.Ganiga, BCA, Dr. B. B. Hegde First Grade College, Kundapura, during the AI/ML Project Training at MSDC, School of IT Skills, 2026.*
