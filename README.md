# 🛡️ SpamGuard AI – AI-Powered SMS Spam Detection

## Project Overview

SpamGuard AI is a Machine Learning application that identifies whether an SMS message is Spam or Not Spam using Natural Language Processing (NLP).

The system uses TF-IDF for text feature extraction and Multinomial Naive Bayes for message classification.

## Features

- SMS spam and legitimate message classification
- Machine Learning model trained on labelled SMS data
- NLP-based text processing
- Real-time message prediction
- Prediction confidence display
- Recent analysis history
- Interactive Streamlit dashboard

## Technologies Used

- Python
- Pandas
- Scikit-learn
- NLP
- TF-IDF Vectorization
- Multinomial Naive Bayes
- Streamlit
- Joblib

## Machine Learning Workflow

1. Load the SMS Spam Collection dataset.
2. Preprocess and label the messages.
3. Split the dataset into training and testing sets.
4. Convert text into numerical features using TF-IDF.
5. Train a Multinomial Naive Bayes classifier.
6. Evaluate model performance.
7. Save the trained model.
8. Use Streamlit for real-time predictions.

## Model Performance

| Metric | Result |
|---|---:|
| Dataset messages | 5,572 |
| Test messages | 1,115 |
| Accuracy | 97.04% |
| Spam precision | 1.00 |
| Spam recall | 0.78 |

The model achieves 97.04% accuracy on the held-out test dataset. Spam recall is 78%, indicating that some spam messages may be missed.

## Project Structure

```text
AI-Spam-Detection-System/
│
├── dataset/
│   └── SMSSpamCollection
│
├── model/
│   └── spam_classifier.pkl
│
├── train_model.py
├── app.py
├── requirements.txt
└── README.md
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Enter the project folder

```bash
cd AI-Spam-Detection-System
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the model

```bash
python train_model.py
```

### 5. Run the application

```bash
python -m streamlit run app.py
```

## Dataset

SMS Spam Collection Dataset – UCI Machine Learning Repository.

https://archive.ics.uci.edu/dataset/228/sms+spam+collection

## Future Enhancements

- Improve spam detection recall.
- Experiment with additional machine learning algorithms.
- Add more message datasets.
- Deploy the application online.
- Add advanced model evaluation and visualizations.

## Author

**Aditya Naik**

GitHub: https://github.com/adityanaik3702-hub

## Disclaimer

This project is developed for educational and demonstration purposes. Predictions are not guaranteed to identify every spam message correctly.