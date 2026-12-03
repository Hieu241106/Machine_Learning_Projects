# Project overview — Spam Email Classification (NumPy only)

## Objective
Apply supervised learning to decide whether an email is spam or not spam, compare the classification approaches named in Practice Exercise 1 (Logistic Regression, SVM, Naive Bayes) plus ensemble methods, and show how the trained model classifies new emails. The lab rules do not allow scikit-learn, so every algorithm and helper is implemented from scratch with NumPy.

## Dataset
`data/raw_data/emails.csv`: 3,000 emails and five columns (`label`, `sender`, `recipient`, `subject`, `body`). The file is a **synthetic demo corpus** produced by `data/scripts/generate_sample_data.py` (seed 42) because real corpora could not be downloaded offline. It contains seven spam families (pharmacy, lottery, loans, phishing, crypto, job scams, replica/gift offers) and six legitimate families (work, personal, academic, orders, newsletters, account notices), with polite "stealth" spam, loud legitimate newsletters, shared boilerplate sentences and about 2% mislabelled rows. `recipient` is an identifier and is not used as a feature.

## Workflow
1. **Data preprocessing:** drop unlabeled/empty/duplicate rows; remove HTML tags, URLs, punctuation and stop words; compute character-frequency features (`!`, `$`, uppercase and digit ratios, URL count, HTML flag, lengths) and the sender domain; stratified 80/20 train/test split.
2. **Feature extraction (NumPy TF-IDF):** TF-IDF (1–2-grams, up to 3,000 terms) on subject+body, TF-IDF on the subject (up to 500 terms), TF-IDF on the sender domain, log-scaled and min-max scaled numeric features. Tree models use a binary view of the same information (term present / numeric feature above a decile threshold).
3. **Model training:** Logistic Regression and linear SVM (L-BFGS), multinomial Naive Bayes, Random Forest and Gradient Boosting, each tuned by 5-fold stratified grid search (F1).
4. **Evaluation:** accuracy, precision, recall, F1 and ROC-AUC on the untouched test set; confusion matrices, ROC curves and error analysis.
5. **Deployment:** save the feature builder and classifier with `pickle` and classify new emails with `scripts/predict.py`.

## Interpretation caveat
Precision and recall matter more than accuracy here: a false positive hides a legitimate email, a false negative lets spam through. Spam is the positive class. Scores on synthetic data are not evidence of real-world performance, and a production filter would also need retraining as spam tactics change.
