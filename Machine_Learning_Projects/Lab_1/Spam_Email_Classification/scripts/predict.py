"""Practice 1, step 4: Model deployment - classify new, unseen emails with the saved model.

Usage:
  python scripts/predict.py                       # classify the built-in demo emails
  python scripts/predict.py --csv new_mail.csv    # CSV with columns: sender,subject,body
  python scripts/predict.py --sender a@b.com --subject "Hi" --body "text..."
"""
from pathlib import Path
import sys, argparse, pickle
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np
from data.scripts.csv_io import read_csv, write_csv
from data.scripts.data_preparation import build_features
from model.selection import representation
MODEL = ROOT / "model/saved_models/spam_classifier.pkl"; OUTTAB = ROOT / "outputs/tables"

DEMO = [
 {"sender": "lucky8841@gmail.com", "subject": "CONGRATULATIONS, you have won $50,000!!!", "body": "Your email was selected in our international lottery draw. Reply with your bank details and pay a small processing fee to claim your prize now! http://win-cash7.xyz/claim?id=4821"},
 {"sender": "linh@contoso.com", "subject": "Meeting agenda for Thursday", "body": "Hi Anna, attached is the agenda for our meeting on Thursday at 10:30. Could you please review the budget numbers before the call? Thanks, Linh"},
 {"sender": "security@secure-alert.top", "subject": "Action required: verify your account", "body": "<html><body><p>We detected unusual activity. Click the secure link below to confirm your password and billing information within 24 hours or your account will be suspended.</p></body></html> http://secure-alert9.top/login"},
 {"sender": "mom@yahoo.com", "subject": "Dinner on Saturday?", "body": "Are you free for dinner on Saturday? I will cook your favourite. Call me tonight after work."},
 {"sender": "news@globex.com", "subject": "Weekend sale: 20% off selected items", "body": "Enjoy 20% off selected items this weekend. Free shipping on orders over $50. You can unsubscribe at any time. https://www.globex.com/offers"},
 {"sender": "jobs4u@fast-cash12.biz", "subject": "Work from home and earn $5,000 weekly", "body": "No experience needed. Reply with your personal details and we will send your starter kit. Earn money online in your spare time."},
]

def to_columns(emails):
    """list of dicts -> dict of lists with the columns build_features expects."""
    return {k: [str(e.get(k, "")) for e in emails] for k in ("sender", "subject", "body")}

def classify(emails, bundle):
    """emails: dict of columns {sender, subject, body}. Returns (labels, spam scores)."""
    data = build_features(emails); model = bundle["model"]
    X, B = bundle["builder"].transform_both(data)
    score = model.spam_score(representation(model, X, B))
    return np.where(score >= 0.5, "SPAM", "NOT SPAM"), np.round(score, 4)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--csv"); ap.add_argument("--sender", default=""); ap.add_argument("--subject", default=""); ap.add_argument("--body")
    a = ap.parse_args()
    if not MODEL.exists(): sys.exit("Model not found. Run: python scripts/train_evaluate.py")
    with open(MODEL, "rb") as f: bundle = pickle.load(f)
    if a.csv:
        c = read_csv(a.csv); n = len(next(iter(c.values()))); emails = {k: c.get(k, [""] * n) for k in ("sender", "subject", "body")}
    elif a.body: emails = to_columns([{"sender": a.sender, "subject": a.subject, "body": a.body}])
    else: emails = to_columns(DEMO)
    labels, score = classify(emails, bundle)
    OUTTAB.mkdir(parents=True, exist_ok=True)
    write_csv(OUTTAB / "new_email_predictions.csv", {"sender": emails["sender"], "subject": emails["subject"], "Prediction": labels, "Spam_score": score})
    print(f"Model: {bundle['name']}")
    print(f"{'sender':28s} {'subject':46s} {'Prediction':10s} Spam_score")
    for s, t, l, p in zip(emails["sender"], emails["subject"], labels, score): print(f"{s[:27]:28s} {t[:45]:46s} {l:10s} {p:.4f}")
    print(f"Saved -> {OUTTAB / 'new_email_predictions.csv'}")
if __name__ == "__main__": main()
