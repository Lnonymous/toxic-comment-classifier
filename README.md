# 🚨 Toxic Comment Classifier

A machine learning-powered Streamlit application that classifies comments as toxic across 6 different toxicity categories using the Kaggle Jigsaw Toxic Comment Classification dataset.

## Features

- **Multi-label Classification**: Detects 6 types of toxicity in one comment:
  - Toxic
  - Severe Toxic
  - Obscene
  - Threat
  - Insult
  - Identity Hate

- **Interactive Web UI**: Built with Streamlit for easy use
  - Real-time predictions
  - Confidence score visualization
  - Color-coded result cards
  - Example toxic comment for testing

- **Production-Ready ML Pipeline**:
  - TF-IDF text vectorization with bigrams
  - OneVsRest LinearSVC multi-label classifier
  - Probability calibration for reliable confidence scores
  - Comprehensive evaluation metrics

## Project Structure

```
toxic_comment_classifier/
├── app.py                  # Streamlit web application
├── train.py                # Model training script
├── requirements.txt        # Python dependencies
├── README.md              # This file
├── data/
│   └── train.csv          # Kaggle dataset (download required)
└── model/
    ├── model.pkl          # Trained classifier (auto-generated)
    └── vectorizer.pkl     # TF-IDF vectorizer (auto-generated)
```

## Setup Instructions

### 1. Clone or Download the Project

```bash
cd toxic_comment_classifier
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the Dataset

1. Go to: https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge/data
2. Sign in with your Kaggle account (create one if needed)
3. Download **train.csv**
4. Place it in the `data/` folder of this project

The dataset contains ~160K training comments with 6 binary toxicity labels.

### 4. Train the Model

```bash
python train.py
```

This will:
- Load and clean the dataset
- Vectorize text using TF-IDF
- Train a multi-label classifier
- Generate evaluation metrics
- Save the trained model and vectorizer

**Training takes 5-15 minutes depending on your machine.**

### 5. Launch the App

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501/`

## Usage

1. **Enter a Comment**: Type or paste any comment in the text area
2. **Click "Analyze"**: Get toxicity predictions across 6 categories
3. **Review Results**:
   - Overall verdict (TOXIC or CLEAN)
   - Per-category detection status with confidence scores
   - Visual confidence chart
   - Summary statistics

### Try an Example

Click the "Try Example" button to load a sample toxic comment and see how the model classifies it.

## Model Details

### Text Preprocessing
- Lowercase conversion
- URL removal
- Email removal
- Special character removal
- Whitespace normalization

### Vectorization
- **Algorithm**: TF-IDF (Term Frequency-Inverse Document Frequency)
- **Max Features**: 50,000
- **N-grams**: (1,2) - unigrams and bigrams
- **Min DF**: 2 (minimum document frequency)
- **Max DF**: 0.95 (maximum document frequency)

### Classification
- **Algorithm**: MultiOutputClassifier with LinearSVC
- **Multi-label**: Each comment can have multiple toxicity types
- **Probability Calibration**: Sigmoid transformation of LinearSVC decision_function scores
- **Training samples**: ~157K comments (after cleaning)

### Evaluation Metrics
The model is evaluated on:
- **Per-label F1-Scores**: Harmonic mean of precision and recall
- **Per-label ROC-AUC**: Area under the receiver operating characteristic curve
- **Macro F1-Score**: Average F1-score across all labels
- **Macro ROC-AUC**: Average ROC-AUC across all labels

## Requirements

- Python 3.7+
- scikit-learn
- pandas
- numpy
- streamlit
- joblib
- matplotlib
- scipy
- regex

See `requirements.txt` for specific versions.

## Performance

Typical model performance on the test set:

- **Macro F1-Score**: ~0.48
- **Macro ROC-AUC**: ~0.95
- **Per-label ROC-AUC**: 0.85 - 0.98 depending on category

Performance varies based on data splits and hyperparameters.

## Troubleshooting

### "Model files not found" Error
- Run `python train.py` to train and save the model
- Ensure `model/model.pkl` and `model/vectorizer.pkl` exist

### Out of Memory Error
- Your machine may lack sufficient RAM
- Reduce `max_features` in `train.py` from 50,000 to 10,000
- Or use a machine with more RAM

### Streamlit Not Found
- Ensure all dependencies are installed: `pip install -r requirements.txt`
- Use a virtual environment for clean installation

## License

This project uses the Jigsaw/Google Toxic Comment Classification dataset.
See the Kaggle page for dataset licensing terms.

## References

- Kaggle Challenge: https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge
- Streamlit Docs: https://docs.streamlit.io/
- Scikit-learn Docs: https://scikit-learn.org/

---

**Created with ❤️ for safer online communities**
