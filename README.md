# 🛡️ SpamShield – Email Spam Detector

A desktop application built with **Python and Tkinter** that classifies
emails as **SPAM** or **NORMAL** using machine learning, and keeps a
searchable history of every analysis.

## ✨ Features

- Spam detection with **TF-IDF + Multinomial Naive Bayes**
- Confidence score for every prediction, shown with a progress bar
- **Dashboard** with total emails analyzed, spam count, normal count and model accuracy
- **Email Analyzer**: paste a subject and body, then get an instant result
- **History** page backed by a local **SQLite** database:
  - Search by subject or body
  - Filter by SPAM / NORMAL
  - View full email details (double-click a row)
  - Delete one record or clear everything
  - **Export to CSV**
- Modern dark UI with a sidebar and color-coded results

## 🧠 How It Works

1. The dataset is loaded and cleaned (duplicates removed, labels converted to 0/1).
2. Text is lowercased, stripped of non-letters and stopwords, and stemmed with the Porter stemmer (NLTK).
3. Features are extracted with `TfidfVectorizer` (top 3000 terms).
4. A `MultinomialNB` model is trained on 80% of the data and tested on the remaining 20%.
5. When you analyze an email, the subject and body are combined, cleaned the same way, and classified. The result is saved to SQLite.

## 📦 Dataset

The model is trained on the **SMS Spam Collection** dataset, which is not
included in this repository. Download it and place **one** of these files
in the same folder as `spamshield.py`:

| File | Format |
|------|--------|
| `spam.csv` | Kaggle version (columns `v1`, `v2`) |
| `data.csv` | CSV with columns `label` and `text` |
| `SMSSpamCollection` | Original UCI tab-separated file |

Sources:
- [Kaggle: SMS Spam Collection Dataset](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)
- [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)

## 🚀 Installation and Run

Requirements: **Python 3.8+** (tkinter is included with Python).

```bash
git clone https://github.com/faisal3233/spamshield-email-spam-detector.git
cd spamshield-email-spam-detector
pip install -r requirements.txt
```

Put the dataset file in the project folder, then run:

```bash
python spamshield.py
```

> The first run downloads the NLTK stopwords list, so an internet connection is needed once.
> Linux users: if tkinter is missing, run `sudo apt install python3-tk`

## 🎮 How to Use

1. Open **Analyze Email** from the sidebar.
2. Enter a subject and/or paste the email body.
3. Click **ANALYZE EMAIL** to see the result and confidence.
4. Open **Dashboard** for an overview, or **History** to search, view, delete or export past results.

## ⚠️ Limitations

- The model is trained on **SMS** messages, so results on long, formal emails are estimates and may be less accurate.
- Naive Bayes is a simple baseline. It does not understand context, links or attachments.
- Results are not a guarantee. Do not rely on this app as your only protection.

## 🔮 Future Improvements

- Train on a real email dataset
- Compare more models (Logistic Regression, SVM)
- Save and load the trained model so startup is faster
- Show the words that influenced each prediction
- Add screenshots and a demo GIF

## 📄 License

MIT License. See [LICENSE](LICENSE).

## 👤 Author

**Faisal** – [GitHub](https://github.com/faisal3233)
