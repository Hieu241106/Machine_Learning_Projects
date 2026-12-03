"""Clean the raw emails and build features (Practice 1, step 1: Data Preprocessing).

Pure Python + NumPy: regular expressions for cleaning, NumPy arrays for the numeric features.
"""
from pathlib import Path
import html
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from data.scripts.csv_io import read_csv, write_csv
from data.scripts.stop_words import STOP_WORDS

SRC = ROOT / "data/raw_data/emails.csv"
OUT = ROOT / "data/processed/emails_clean.csv"
HTML_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.I)
FREE_MAIL = {"gmail.com", "yahoo.com", "outlook.com", "hotmail.com"}
ALIASES = {"label": ["label", "category", "class", "v1", "spam", "target"],
           "body": ["body", "text", "message", "email", "v2", "content"],
           "subject": ["subject", "title"], "sender": ["sender", "from"], "recipient": ["recipient", "to"]}
LABELS = {"spam": 1, "1": 1, "ham": 0, "not spam": 0, "0": 0, "legitimate": 0}
# Character-frequency / structure features (computed on the RAW text, before cleaning)
NUMERIC_FEATURES = ["n_exclaim", "n_dollar", "upper_ratio", "digit_ratio", "n_urls", "has_html", "subject_len", "body_len"]


def read_raw(path=SRC):
    """Read the raw CSV and map its columns to label/body/subject/sender/recipient."""
    cols = read_csv(path)
    n = len(next(iter(cols.values())))
    out = {}
    for target, names in ALIASES.items():
        col = next((c for c in names if c in cols), None)
        out[target] = list(cols[col]) if col else [""] * n
    return out


def normalize_label(values):
    """'spam'/'1' -> 1, 'ham'/'not spam'/'0' -> 0, anything else -> None."""
    return [LABELS.get(str(v).strip().lower()) for v in values]


def clean_text(text):
    """Lowercase, remove HTML tags, URLs and punctuation, drop stop words."""
    t = html.unescape(HTML_RE.sub(" ", str(text)))
    t = URL_RE.sub(" urltoken ", t).lower()
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    return " ".join(w for w in t.split() if w not in STOP_WORDS and len(w) > 1)


def build_features(data):
    """Create model inputs from the raw columns subject/sender/body. Reused by scripts/predict.py."""
    subject = [str(s) for s in data["subject"]]
    body = [str(b) for b in data["body"]]
    sender = [str(s) for s in data["sender"]]
    rows = []
    for s, b in zip(subject, body):
        raw = s + " " + b
        letters = max(len(re.findall(r"[A-Za-z]", raw)), 1)
        rows.append([raw.count("!"), raw.count("$"), len(re.findall(r"[A-Z]", raw)) / letters,
                     len(re.findall(r"\d", raw)) / max(len(raw), 1), len(URL_RE.findall(raw)),
                     int(bool(HTML_RE.search(b))), len(s), len(b)])
    domains = []
    for s in sender:
        m = re.search(r"@([^\s>]+)", s)
        domains.append(m.group(1).lower() if m else "unknown")
    out = dict(data)
    out.update({"subject": subject, "body": body, "sender": sender,
                "numeric": np.array(rows, dtype=float).reshape(len(subject), len(NUMERIC_FEATURES)),
                "sender_domain": domains,
                "is_free_mail": np.array([int(d in FREE_MAIL) for d in domains]),
                "subject_clean": [clean_text(s) for s in subject],
                "text_clean": [clean_text(s + " " + b) for s, b in zip(subject, body)]})
    return out


def load_processed(path=OUT):
    """Load data/processed/emails_clean.csv as a dict of numpy arrays / lists (one entry per column)."""
    c = read_csv(path)
    data = {"email_id": np.array(c["email_id"], dtype=int), "label": np.array(c["label"], dtype=int),
            "label_name": c["label_name"], "sender": c["sender"], "recipient": c["recipient"], "subject": c["subject"],
            "sender_domain": c["sender_domain"], "subject_clean": c["subject_clean"], "text_clean": c["text_clean"],
            "is_free_mail": np.array(c["is_free_mail"], dtype=int),
            "numeric": np.column_stack([np.array(c[f], dtype=float) for f in NUMERIC_FEATURES])}
    return data


def main():
    raw = read_raw()
    labels = normalize_label(raw["label"])
    n0 = len(labels)
    seen, keep = set(), []
    for i, (lab, subj, body) in enumerate(zip(labels, raw["subject"], raw["body"])):
        key = (subj, body)
        if lab is None or body.strip() == "" or key in seen:   # unlabeled, empty or duplicate email
            continue
        seen.add(key)
        keep.append(i)
    data = {k: [v[i] for i in keep] for k, v in raw.items()}
    labels = np.array([labels[i] for i in keep], dtype=int)
    data = build_features(data)
    ok = np.array([len(t) > 0 for t in data["text_clean"]])    # drop emails that are empty after cleaning
    out = {"email_id": np.arange(1, ok.sum() + 1), "label": labels[ok],
           "label_name": ["spam" if v else "ham" for v in labels[ok]]}
    for k in ("sender", "recipient", "subject", "sender_domain", "subject_clean", "text_clean"):
        out[k] = [v for v, o in zip(data[k], ok) if o]
    out["is_free_mail"] = data["is_free_mail"][ok]
    for j, f in enumerate(NUMERIC_FEATURES):
        out[f] = data["numeric"][ok, j]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    write_csv(OUT, out)
    print(f"Prepared {int(ok.sum())} emails (from {n0} raw rows; spam share {labels[ok].mean():.1%}) -> {OUT}")


if __name__ == "__main__":
    main()
