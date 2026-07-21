# Movie Genre Classifier (IMDb Plot Summaries)

A beginner-friendly NLP project that predicts a movie's **genre** from its
**plot summary**, using TF-IDF text features and classic ML classifiers
(Logistic Regression, Naive Bayes, or Linear SVM).

This zip is a **fully working starter project** with a small sample dataset
so you can run it immediately. Swap in the real Kaggle dataset (instructions
below) to get much better accuracy.

## 1. What's in this folder

```
genre_classifier/
├── data/
│   └── sample_train.csv     # small demo dataset (plot + genre)
├── model/                   # trained model gets saved here
├── train.py                 # trains the classifier
├── predict.py                # use the trained model on new text
└── README.md                 # this file
```

## 2. Setup

You need Python 3.8+ and these packages:

```bash
pip install pandas scikit-learn joblib
```

## 3. Quick start (using the included sample data)

```bash
cd genre_classifier
python train.py
```

This will:
- Load `data/sample_train.csv`
- Clean and vectorize the plot text with TF-IDF (unigrams + bigrams)
- Train a Logistic Regression classifier
- Print accuracy, a classification report, and a confusion matrix
- Save the trained model to `model/genre_classifier.joblib`

Then try a prediction:

```bash
python predict.py --text "A detective must catch a serial killer before he strikes again."
python predict.py --interactive
```

## 4. Getting the real, full-size IMDb dataset from Kaggle

The sample CSV here only has ~37 rows — just enough to prove the code works.
For real accuracy, get the actual "Genre Classification Dataset IMDb" from
Kaggle:

1. Go to https://www.kaggle.com/datasets and search **"Genre Classification
   Dataset IMDb"** (by user `hijest`), or use this direct search:
   `https://www.kaggle.com/search?q=genre+classification+dataset+imdb`
2. Click **Download** (you'll need a free Kaggle account, and Kaggle may ask
   you to accept the dataset's terms).
3. Unzip it. You'll typically get files like:
   - `train_data.txt` (format: `ID ::: TITLE ::: GENRE ::: DESCRIPTION`)
   - `test_data.txt`
   - `test_data_solution.txt`
4. Convert it to the CSV format this project expects (`plot`, `genre`
   columns). Example conversion script:

```python
import pandas as pd

rows = []
with open("train_data.txt", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split(" ::: ")
        if len(parts) == 4:
            _, title, genre, plot = parts
            rows.append({"title": title, "genre": genre.strip(), "plot": plot.strip()})

df = pd.DataFrame(rows)
df.to_csv("data/train.csv", index=False)
print(df.shape, df["genre"].value_counts())
```

5. Train on the real data:

```bash
python train.py --data data/train.csv
```

## 5. Trying different models

```bash
python train.py --data data/train.csv --model nb       # Naive Bayes (fast baseline)
python train.py --data data/train.csv --model logreg    # Logistic Regression (good default)
python train.py --data data/train.csv --model svm       # Linear SVM (often strong on text)
```

## 6. Using your own column names

If your CSV has different column names than `plot` / `genre`:

```bash
python train.py --data data/train.csv --text-col description --label-col category
```

## 7. Ideas to improve accuracy further

- Use `TfidfVectorizer(max_features=50000, ngram_range=(1,2))` on the full
  dataset (already the default here — full data just gives it more to learn from).
- Try `class_weight="balanced"` in Logistic Regression / SVM if some genres
  are much rarer than others.
- Try word embeddings (e.g. spaCy vectors, or `sentence-transformers`) instead
  of TF-IDF, then feed the embeddings into the same classifiers.
- Try a fine-tuned transformer (e.g. DistilBERT) via Hugging Face for the
  best accuracy, at the cost of more compute/setup complexity.
