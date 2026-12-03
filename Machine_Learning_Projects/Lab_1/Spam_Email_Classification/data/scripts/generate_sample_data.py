"""Generate a synthetic labelled email corpus (offline demo data).

The sandbox used to build this project has no internet access, so the real corpora
(SpamAssassin, Enron-Spam, Kaggle) could not be downloaded. This script creates a
realistic-looking dataset with sender, recipient, subject and body so the full
workflow can run. It deliberately includes hard cases: polite "stealth" spam,
loud legitimate newsletters and genuine account-security notices.

To use a real dataset, replace data/raw_data/emails.csv (see README)."""
from pathlib import Path
import csv, random
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/raw_data/emails.csv"
N_EMAILS, SPAM_SHARE, SEED, LABEL_NOISE = 3000, 0.38, 42, 0.02
rng = random.Random(SEED)

SPAM = {
 "pharma": (["Cheap meds without prescription", "Save 80% on pharmacy orders today", "Your discreet pharmacy discount is ready", "Order pills online - no doctor needed", "Limited time: premium tablets at lowest price"],
  ["Buy {drug} online without a prescription and save up to {pct}% today.", "Our licensed overseas pharmacy ships worldwide in plain packaging.", "Order now and get free pills with every purchase.", "No doctor visit required, order in just two minutes.", "Guaranteed lowest prices on all brand medications.", "Click here to claim your discount before it expires.", "Thousands of satisfied customers trust our discreet service.", "Special offer: buy 90 tablets and get 30 more absolutely free."]),
 "lottery": (["Congratulations, you have won ${amount}", "Claim your prize now", "You are our lucky winner", "Final notice: unclaimed lottery winnings", "Your email was selected in the international draw"],
  ["Your email address was randomly selected in our international lottery draw.", "You have won the sum of ${amount} USD and must claim it within 48 hours.", "To receive your winnings, reply with your full name, address and bank details.", "A small processing fee is required before the funds can be released.", "Contact our claims agent {name} immediately to avoid forfeiting your prize.", "This is not a joke, your prize is waiting for you.", "Keep this information confidential until your claim is processed."]),
 "loan": (["Pre-approved loan, no credit check", "Get cash today up to ${amount}", "Lower your mortgage payment now", "Eliminate your debt fast", "Urgent: your loan offer expires tonight"],
  ["You are pre-approved for a personal loan of up to ${amount} with no credit check.", "Get the cash you need deposited in your account within 24 hours.", "Consolidate all your debts into one low monthly payment today.", "Rates have dropped to {rate}% APR, apply before this offer ends.", "No paperwork, no collateral and no hidden fees, guaranteed approval.", "Act now because this special rate will not last.", "Simply fill out the short form at the link below to receive your money."]),
 "phishing": (["Action required: verify your account", "Your account has been suspended", "Security alert: unusual sign-in detected", "Confirm your password within 24 hours", "Payment failed - update your billing details"],
  ["We detected unusual activity on your account and it has been temporarily limited.", "To restore access, please verify your identity by confirming your login details.", "Failure to update your information within 24 hours will result in permanent suspension.", "Click the secure link below to confirm your password and billing information.", "Your payment method was declined, please update your card details immediately.", "This is an automated message from the security team, do not ignore it.", "Log in now to avoid losing access to your account."]),
 "crypto": (["Double your bitcoin in 7 days", "Hot stock tip: 500% gains expected", "Make passive income from home", "Exclusive crypto investment opportunity", "Guaranteed returns, join our trading group"],
  ["Our trading bot delivers guaranteed returns of {pct}% every week.", "Invest just ${small} today and watch your money double in days.", "Join thousands of members already earning passive income from crypto.", "Insiders say this penny stock is about to explode, buy before Monday.", "There is absolutely no risk and you can withdraw your profits anytime.", "Limited spots available, register now to secure your place.", "Send your deposit to the wallet address below to get started."]),
 "jobscam": (["Work from home and earn ${amount} weekly", "Urgent hiring: no experience needed", "Be your own boss today", "Earn money online in your spare time", "Part-time job offer, immediate start"],
  ["Earn up to ${amount} per week working only two hours a day from home.", "No experience or special skills needed, we will train you for free.", "We are urgently hiring data entry assistants for immediate start.", "Reply with your personal details and we will send your starter kit.", "Thousands of people have already quit their jobs thanks to this simple system.", "Payment is made weekly and guaranteed, join today."]),
 "replica": (["Rolex watches 90% off", "Designer handbags at unbelievable prices", "Free gift card inside, open now", "Amazing deal just for you", "Exclusive clearance, everything must go"],
  ["Buy luxury watches and handbags at {pct}% off the retail price.", "Our replicas are identical to the originals and ship in 24 hours.", "Congratulations, you qualify for a free ${small} gift card.", "Order today and receive free shipping plus a bonus gift.", "Hurry, only a few items left at this crazy price.", "Click now to see your exclusive discount.", "Unsubscribe below if you wish to stop receiving offers."]),
}
HAM = {
 "work": (["Meeting agenda for {day}", "Q{q} budget review", "Re: project timeline", "Updated slides for tomorrow", "Quick question about the report"],
  ["Attached is the agenda for our meeting on {day} at {time}.", "Could you please review the budget numbers before the call?", "I updated the project timeline and moved the deadline to next {day}.", "Let me know if the new schedule works for your team.", "The client asked for a revised proposal by the end of the week.", "I will present the quarterly results and share the slides afterwards.", "Can we move our one-on-one to {day} afternoon?", "Please find the minutes from yesterday's discussion below."]),
 "personal": (["Dinner on Saturday?", "Photos from the trip", "Happy birthday!", "Are you coming to the reunion?", "Thanks for your help"],
  ["It was great seeing you last weekend, the kids had a wonderful time.", "Are you free for dinner on {day}? Mom wants to cook.", "I attached some photos from our trip to the coast.", "Thanks so much for helping me move, I really appreciate it.", "Let me know if you want to grab coffee this week.", "Happy birthday! Hope you have a fantastic day with family.", "I will call you tonight after work to talk about the holidays."]),
 "academic": (["Assignment deadline extended", "Reading list for next week", "Seminar announcement", "Feedback on your draft", "Lab session reschedule"],
  ["The deadline for the assignment has been extended until {day}.", "Please read chapters three and four before the next lecture.", "I reviewed your draft and left comments in the shared document.", "The seminar will cover recent advances in machine learning.", "Office hours are on {day} from {time}, feel free to drop by.", "Your project group should submit the final report through the course page.", "The lab session is moved to room 204 because of maintenance."]),
 "orders": (["Your order has shipped", "Receipt for your purchase", "Delivery scheduled for {day}", "Your invoice is attached", "Booking confirmation"],
  ["Thank you for your order, it has shipped and should arrive by {day}.", "Your receipt is attached for your records.", "You can track your package using the tracking number provided in your account.", "Your booking is confirmed for {day}, please bring a valid ID.", "The invoice total of ${small} has been charged to your card ending in 4421.", "If you have any questions about your order, simply reply to this email."]),
 "newsletter": (["This week's newsletter", "Weekend sale: {pct}% off selected items", "New arrivals just for you", "Your monthly digest", "Free shipping on orders over $50"],
  ["Enjoy {pct}% off selected items this weekend with code SPRING{pct}.", "Free shipping is available on all orders over $50.", "Check out our new arrivals and this month's featured articles.", "This offer is valid until {day} and cannot be combined with other discounts.", "You are receiving this newsletter because you subscribed on our website.", "You can unsubscribe or manage your preferences at any time.", "Our team shared a few tips on how to get the most from your membership."]),
 "account": (["Your password was changed", "New sign-in to your account", "Your monthly statement is ready", "Security tips from our team", "Two-factor authentication enabled"],
  ["We noticed a new sign-in to your account from a new device, if this was you no action is needed.", "Your monthly statement is now available in your online account.", "You recently changed your password, contact support if you did not make this change.", "Two-factor authentication has been enabled for your account.", "For your security, we never ask for your password by email.", "You can review recent activity by logging in directly through our official app."]),
}
GENERIC = ["Please let me know if you have any questions.", "Thank you for your time.", "Click the link below for more details.", "I look forward to hearing from you.", "Please reply to this email at your earliest convenience.", "Visit our website for more information.", "This message is intended for the recipient only.", "Have a great day.", "Feel free to contact us anytime.", "See the details below.", "Your account details are available on our website.", "Thanks again for your support."]
NAMES = ["Anna","Minh","David","Linh","Sarah","John","Mai","Peter","Lucy","Tom","Hoa","Emma","Kevin","Nga","Daniel"]
DAYS = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday"]
DRUGS = ["Xanax","Viagra","Cialis","Valium","Ambien","Tramadol"]
FREE = ["gmail.com","yahoo.com","outlook.com","hotmail.com"]
COMPANIES = ["acme","northwind","contoso","globex","initech","umbrella","stark","wayne","hooli","vandelay"]
SHADY_TLD = ["xyz","top","info","biz","click","online"]
WORDS = ["secure","best","deal","win","cash","fast","promo","reward","prime","offer","alert","safe"]
def fill(s):
    return s.format(drug=rng.choice(DRUGS), pct=rng.choice([10,20,30,50,70,80,90]), amount=rng.choice(["500","1,000","2,500","5,000","10,000","50,000"]),
                    small=rng.choice(["20","50","100","250","500"]), name=rng.choice(NAMES), rate=rng.choice([2.9,3.5,4.1,5.2]),
                    day=rng.choice(DAYS), time=rng.choice(["9:00","10:30","14:00","16:15"]), q=rng.choice([1,2,3,4]))
def url(is_spam):
    if rng.random() < (0.7 if is_spam else 0.12):
        return f"http://{rng.choice(WORDS)}-{rng.choice(WORDS)}{rng.randint(1,99)}.{rng.choice(SHADY_TLD)}/{rng.choice(WORDS)}?id={rng.randint(1000,99999)}"
    return f"https://www.{rng.choice(COMPANIES)}.com/{rng.choice(['account','offers','news','help','orders'])}"
def sender(is_spam):
    n = rng.choice(NAMES).lower()
    if is_spam:
        r = rng.random()
        if r < 0.45: return f"{n}{rng.randint(100,9999)}@{rng.choice(FREE)}"
        if r < 0.60: return f"{n}@{rng.choice(COMPANIES)}.com"
        return f"{rng.choice(WORDS)}{rng.randint(1,99)}@{rng.choice(WORDS)}-{rng.choice(WORDS)}.{rng.choice(SHADY_TLD)}"
    r = rng.random()
    if r < 0.45: return f"{n}.{rng.choice(NAMES).lower()}@{rng.choice(FREE)}"
    if r < 0.57: return f"{n}@{rng.choice(WORDS)}-{rng.choice(WORDS)}.{rng.choice(SHADY_TLD)}"
    return f"{n}@{rng.choice(COMPANIES)}.com"
def make_email(is_spam):
    cats = SPAM if is_spam else HAM
    subj_pool, sent_pool = cats[rng.choice(list(cats))]
    stealth = rng.random() < (0.55 if is_spam else 0.0)       # polite spam hiding among normal sentences
    loud = rng.random() < (0.40 if is_spam else 0.12)
    n_sent = rng.randint(3, 6)
    p_cat = 0.18 if stealth else 0.60
    body = []
    for _ in range(n_sent):
        if rng.random() < p_cat: body.append(rng.choice(sent_pool))
        elif stealth and rng.random() < 0.5: body.append(rng.choice([s for c in HAM.values() for s in c[1]]))
        else: body.append(rng.choice(GENERIC))
    if not is_spam and rng.random() < 0.35:                   # legit mail that borrows spam-like phrases
        body += rng.sample([s for c in SPAM.values() for s in c[1]][::4], rng.randint(1, 2))
    if stealth and not any(s in sent_pool for s in body): body.append(rng.choice(sent_pool))
    body = [fill(s) for s in body]
    subject = fill(rng.choice(subj_pool))
    if stealth and rng.random() < 0.5: subject = fill(rng.choice([x for c in HAM.values() for x in c[0]]))
    if not is_spam and rng.random() < 0.08: subject = fill(rng.choice([x for c in SPAM.values() for x in c[0]]))
    if loud:
        body = [s.replace(".", "!") if rng.random() < 0.6 else s for s in body]
        if rng.random() < 0.5: subject = subject.upper()
        if rng.random() < 0.5: subject += "!!!"
        if is_spam and rng.random() < 0.4: body.insert(rng.randrange(len(body)), "FREE $$$ BONUS")
    if rng.random() < 0.55: body.append(f"Visit: {url(is_spam)}")
    if not is_spam and rng.random() < 0.15: subject = rng.choice(["Re: ", "Fwd: "]) + subject
    greeting = rng.choice(["Dear friend,", "Dear customer,", "Hello,", f"Dear {rng.choice(NAMES)},"] if is_spam else [f"Hi {rng.choice(NAMES)},", f"Hello {rng.choice(NAMES)},", "Hello,", f"Dear {rng.choice(NAMES)},"])
    text = greeting + " " + " ".join(body) + " " + rng.choice(["Best regards,", "Thanks,", "Sincerely,", "Regards,", ""]) + " " + rng.choice(NAMES)
    if rng.random() < (0.35 if is_spam else 0.20):
        text = "<html><body><p>" + text.replace(". ", ".</p><p>") + "</p></body></html>"
    if rng.random() < LABEL_NOISE: is_spam = not is_spam        # annotation noise (real corpora contain mislabelled mail)
    return {"label": "spam" if is_spam else "ham", "sender": sender(is_spam), "recipient": f"{rng.choice(NAMES).lower()}{rng.randint(1,99)}@example.org", "subject": subject, "body": text}
def main():
    rows = [make_email(rng.random() < SPAM_SHARE) for _ in range(N_EMAILS)]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["label","sender","recipient","subject","body"]); w.writeheader(); w.writerows(rows)
    print(f"Generated {len(rows)} synthetic emails -> {OUT}")
if __name__ == "__main__": main()
