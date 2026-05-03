# ---------------------------------------------------------------------------
# SECTION 0 – Imports
# ---------------------------------------------------------------------------
import re
import random
import math
import json
from datetime import datetime, timedelta
from collections import Counter, defaultdict

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor":   "#FAFAFA",
    "axes.grid":        True,
    "grid.color":       "#E0E0E0",
    "grid.linestyle":   "--",
    "font.family":      "DejaVu Sans",
    "axes.spines.top":  False,
    "axes.spines.right":False,
})
random.seed(77)

# ===========================================================================
# SECTION 1 – TICKET CORPUS BUILDER (1,000 documents)
# ===========================================================================

FAULT_CATEGORIES = {
    "billing_dispute"    : ["double charged", "incorrect invoice", "refund pending", "payment declined",
                            "overcharged", "billing error", "credit card issue", "transaction failed",
                            "unexpected fee", "charge not recognised"],
    "shipment_issue"     : ["not received", "delivery overdue", "tracking stuck", "lost in transit",
                            "wrong address", "courier missing", "item arrived broken", "late shipment",
                            "dispatch error", "parcel returned"],
    "hardware_fault"     : ["screen cracked", "device dead", "overheating", "battery draining",
                            "physical damage", "stopped charging", "buttons unresponsive",
                            "port broken", "speaker blown", "manufacturing fault"],
    "software_error"     : ["app not loading", "update failed", "system freeze", "login loop",
                            "sync failing", "error code", "firmware issue", "crash on startup",
                            "notification bug", "data not saving"],
    "access_problem"     : ["password reset failed", "account suspended", "two-step broken",
                            "email not received", "locked out", "unauthorised login",
                            "profile deleted", "sign-in error", "verification code missing"],
    "warranty_return"    : ["return request", "warranty claim", "exchange needed", "repair booking",
                            "out of warranty", "wrong item sent", "missing accessories",
                            "damaged on arrival", "replacement required", "refund claim"],
    "pre_sales_query"    : ["product specifications", "compatibility question", "stock availability",
                            "price match", "feature comparison", "release schedule",
                            "upgrade advice", "bundle options", "trade-in value"],
    "general_comment"    : ["great service", "very satisfied", "disappointed overall",
                            "suggestion for app", "loyal customer feedback",
                            "support experience", "recommendation", "overall impression"],
}

URGENCY_RULES = {
    "critical": ["fraud", "unauthorised", "security breach", "fire hazard", "injury",
                 "data stolen", "identity theft", "emergency", "illegal charge", "hacked"],
    "high"    : ["broken", "dead on arrival", "overheating", "account locked", "double charged",
                 "not working", "malfunction", "refund urgent", "can't login", "defective"],
    "medium"  : ["delayed", "update failed", "warranty", "exchange", "wrong item",
                 "slow performance", "return request", "error message", "freezing"],
    "low"     : ["inquiry", "question", "suggestion", "feedback", "specifications",
                 "comparison", "recommendation", "stock check", "compliment"],
}

TICKET_BANK = {
    "billing_dispute": [
        ("I've been billed twice for the same Samsung Galaxy order. Please reverse one charge immediately.", "negative", "high"),
        ("My invoice total is wrong — the website showed a lower price at checkout than what was charged.", "negative", "high"),
        ("Payment was deducted three times but my order still shows as unpaid. Urgent help needed!", "negative", "high"),
        ("I submitted a refund request two weeks ago and have had no update. Order ref: {ref}.", "negative", "medium"),
        ("Could you explain the handling fee on my latest invoice? It wasn't mentioned at checkout.", "neutral", "low"),
    ],
    "shipment_issue": [
        ("My Samsung Galaxy Tab was due four days ago. The tracking page hasn't updated since Tuesday.", "negative", "high"),
        ("Parcel arrived completely crushed. The device inside is damaged and unusable.", "negative", "high"),
        ("Wrong model delivered — I ordered Galaxy S24 Ultra but received the base S24.", "negative", "high"),
        ("Shipment is three days overdue and the courier is not answering my calls.", "negative", "medium"),
        ("Just checking in on my order. Tracking hasn't moved in 48 hours — is everything okay?", "neutral", "low"),
    ],
    "hardware_fault": [
        ("The display on my Galaxy S24 cracked internally with no impact. This is a manufacturing defect.", "negative", "critical"),
        ("Battery drops from full to empty in under three hours. My previous Samsung lasted all day.", "negative", "high"),
        ("Device gets dangerously hot during normal use. I'm concerned about safety.", "negative", "critical"),
        ("My Galaxy Buds stopped working after four weeks of light use. Very let down.", "negative", "high"),
        ("Camera on the Galaxy S24 produces blurry results in standard lighting. Not as advertised.", "negative", "medium"),
    ],
    "software_error": [
        ("Samsung Health app crashes every time I try to log a workout. Running Android 14.", "negative", "high"),
        ("Since the last One UI update my smartwatch has stopped syncing with the phone.", "negative", "high"),
        ("Error 502 appears whenever I try to open Samsung Pay. Has been happening for two days.", "negative", "medium"),
        ("The Samsung app freezes for 20 seconds on launch. Reinstalling didn't help.", "negative", "medium"),
        ("The login button on the Samsung Members app is unresponsive on the new update.", "negative", "high"),
    ],
    "access_problem": [
        ("My Samsung account is locked and the password reset email never arrives.", "negative", "high"),
        ("Someone logged into my Samsung account from an unknown device. Please investigate!", "negative", "critical"),
        ("Two-step verification is broken — the SMS code does not arrive on my registered number.", "negative", "medium"),
        ("I have two Samsung accounts using the same email. Can you consolidate them?", "neutral", "low"),
        ("All my purchase history has vanished from my Samsung account after the app update.", "negative", "medium"),
    ],
    "warranty_return": [
        ("I want to return my Galaxy Watch within the 30-day window. Reference: {ref}.", "neutral", "medium"),
        ("The service centre refused my warranty claim even though the device is four months old.", "negative", "high"),
        ("Received the wrong model in my exchange. Need this corrected urgently.", "negative", "high"),
        ("The replacement unit has the same fault as the original. I'm extremely frustrated.", "negative", "high"),
        ("No charging cable in the box — I need a replacement sent as soon as possible.", "negative", "medium"),
    ],
    "pre_sales_query": [
        ("Is the Galaxy S24 Ultra compatible with third-party wireless chargers?", "neutral", "low"),
        ("When will the Galaxy Tab S10 be available in India? Is there an expected date?", "neutral", "low"),
        ("What are the main differences between the Galaxy S24 and S23? Is the upgrade worthwhile?", "neutral", "low"),
        ("Does the Galaxy Watch 6 work with non-Samsung Android phones?", "neutral", "low"),
        ("I need a tablet recommendation for graphic design work. Which Samsung model fits best?", "positive", "low"),
    ],
    "general_comment": [
        ("The Samsung support agent who helped me today was brilliant. Thank you so much!", "positive", "low"),
        ("Overall I am very disappointed with Samsung lately. Build quality has declined noticeably.", "negative", "low"),
        ("Good product but the support wait times need to be shorter. Mixed experience overall.", "neutral", "low"),
        ("Suggestion: please add an Always-On Display setting to the Samsung app. Would be useful.", "positive", "low"),
        ("Been a loyal Samsung customer for eight years. Generally very happy with the brand.", "positive", "low"),
    ],
}

SUPPORT_CHANNELS = ["Email", "WhatsApp", "Live Chat", "Twitter", "App", "Phone", "Facebook"]
SUPPORT_AGENTS   = ["Agent_K1", "Agent_K2", "Agent_M1", "Agent_M2", "Agent_R1", "Unassigned"]
DEVICE_RANGE     = [
    "Galaxy S24 Ultra", "Galaxy S24", "Galaxy Tab S9", "Galaxy Watch 6",
    "Galaxy Buds2 Pro", "Galaxy Z Fold 5", "Galaxy A54", "Galaxy Book 3 Pro",
]


def build_ticket_corpus(total: int = 1000) -> pd.DataFrame:
    """
    Generate a synthetic corpus of customer support tickets for Samsung.

    Parameters
    ----------
    total : int
        Total tickets to generate (default 1000).

    Returns
    -------
    pd.DataFrame with columns: ticket_ref, channel, device, handler,
    raw_text, submitted_at, fault_category, urgency_level,
    true_sentiment, resolution_hrs, is_resolved, csat_rating.
    """
    print("  [CorpusBuilder] Generating ticket corpus ...")
    rows      = []
    start_dt  = datetime(2024, 1, 1)
    cat_keys  = list(TICKET_BANK.keys())

    for idx in range(1, total + 1):
        category  = random.choices(cat_keys, weights=[15, 18, 20, 15, 10, 12, 6, 4])[0]
        tmpl_list = TICKET_BANK[category]
        raw, sentiment, urgency = random.choice(tmpl_list)
        raw = raw.replace("{ref}", f"SM{random.randint(100000, 999999)}")

        if random.random() < 0.25:
            suffix = random.choice([
                f" Reference: SM{random.randint(100000,999999)}",
                " This is very urgent.",
                " Please respond today.",
                " I have been a Samsung customer for years.",
                " I will escalate if unresolved.",
                f" Device: {random.choice(DEVICE_RANGE)}",
            ])
            raw += suffix

        offset  = random.randint(0, 364)
        ts      = start_dt + timedelta(days=offset,
                                       hours=random.randint(6, 23),
                                       minutes=random.randint(0, 59))

        res_hrs = (random.randint(1, 4)    if urgency == "critical" else
                   random.randint(4, 24)   if urgency == "high"     else
                   random.randint(24, 72)  if urgency == "medium"   else
                   random.randint(48, 120))

        resolved    = random.random() > 0.15
        csat_rating = (random.randint(4, 5) if sentiment == "positive" else
                       random.randint(1, 2) if sentiment == "negative" else
                       random.randint(2, 4))

        rows.append({
            "ticket_ref"    : f"TKT{idx:05d}",
            "channel"       : random.choice(SUPPORT_CHANNELS),
            "device"        : random.choice(DEVICE_RANGE),
            "handler"       : random.choice(SUPPORT_AGENTS),
            "raw_text"      : raw,
            "submitted_at"  : ts,
            "fault_category": category,
            "urgency_level" : urgency,
            "true_sentiment": sentiment,
            "resolution_hrs": res_hrs if resolved else None,
            "is_resolved"   : resolved,
            "csat_rating"   : csat_rating if resolved else None,
        })

    corpus = pd.DataFrame(rows).sort_values("submitted_at").reset_index(drop=True)
    print(f"  [CorpusBuilder] Corpus ready: {len(corpus)} tickets across {len(cat_keys)} fault categories.")
    return corpus


# ===========================================================================
# SECTION 2 – TEXT CLEANING PIPELINE (Module 1)
# ===========================================================================

FILTER_WORDS = {
    "the","a","an","and","or","but","in","on","at","to","for","of","with",
    "is","was","are","were","be","been","being","have","has","had","do",
    "does","did","will","would","could","should","may","might","i","my",
    "we","our","you","your","he","his","she","her","they","their","from",
    "by","as","into","about","after","before","this","that","it","its",
    "very","just","also","so","more","most","all","any","please","hi",
    "hello","dear","team","support","samsung","customer","service",
    "need","want","like","get","got","can","cant","just","still","even",
}


def scrub_text(raw: str) -> str:
    """
    Apply a 6-step text cleaning pipeline to a single ticket.

    Steps:
      1. Lowercase the input.
      2. Strip URLs and web links.
      3. Remove all non-alphabetic characters (keep spaces).
      4. Collapse whitespace.
      5. Tokenise; discard stopwords and tokens under 3 characters.
      6. Rejoin tokens as a clean string.
    """
    txt = raw.lower()
    txt = re.sub(r"http\S+|www\S+", "", txt)
    txt = re.sub(r"[^a-z\s]", " ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    toks = [w for w in txt.split() if w not in FILTER_WORDS and len(w) > 2]
    return " ".join(toks)


# ===========================================================================
# SECTION 3 – POLARITY SCORING ENGINE (Module 6)
# ===========================================================================

AFFIRM_VOCAB = {
    "excellent": 3.0, "outstanding": 3.0, "amazing": 3.0, "fantastic": 2.8,
    "brilliant":  2.8, "perfect":    2.5, "superb":  2.5, "wonderful": 2.5,
    "great":      2.2, "helpful":    2.2, "resolved": 1.8, "satisfied":  1.8,
    "recommend":  2.0, "impressed":  2.0, "happy":   2.0, "good":       1.5,
    "fast":       1.3, "reliable":   1.5, "love":    3.0, "loyal":      1.8,
    "thank":      1.5, "works":      1.2, "easy":    1.3, "quick":      1.3,
    "professional":2.0,"clear":      1.2, "pleased": 1.8,
}

REJECT_VOCAB = {
    "terrible":   3.0, "awful":       3.0, "worst":       3.0, "horrible":  3.0,
    "broken":     2.5, "defective":   2.5, "disappointed": 2.5, "useless":   2.5,
    "frustrated": 2.2, "unacceptable":2.5, "dangerous":   3.0, "malfunction":2.5,
    "crashed":    2.0, "freezing":    1.8, "delayed":     1.5, "wrong":     1.8,
    "missing":    1.5, "failed":      2.0, "error":       1.5, "locked":    1.8,
    "stolen":     3.0, "fraud":       3.0, "slow":        1.3, "damaged":   2.0,
    "refused":    1.8, "ignored":     1.8, "cracked":     2.0, "overheating":2.5,
}

NEGATE_SET   = {"not","no","never","cannot","cant","wont","doesnt","didnt","dont"}
AMPLIFY_SET  = {"very":1.3,"extremely":1.5,"absolutely":1.4,"totally":1.3,
                "incredibly":1.5,"really":1.2,"so":1.2,"highly":1.3,
                "utterly":1.5,"deeply":1.3,"genuinely":1.3}


def compute_polarity(text: str) -> float:
    """
    Compute a normalised polarity score for a ticket in the range (-1, +1).

    Uses a VADER-inspired approach: affirmative and rejection lexicons with
    amplifier scaling and a 4-token negation window, normalised via tanh.
    """
    toks   = re.findall(r"[a-z']+", text.lower())
    total  = 0.0
    neg_w  = 0
    for idx, tok in enumerate(toks):
        if tok in NEGATE_SET:
            neg_w = 4
            continue
        val = AFFIRM_VOCAB.get(tok, 0) or -REJECT_VOCAB.get(tok, 0)
        if val:
            if idx > 0 and toks[idx - 1] in AMPLIFY_SET:
                val *= AMPLIFY_SET[toks[idx - 1]]
            if neg_w > 0:
                val *= -0.7
        total += val
        if neg_w > 0:
            neg_w -= 1
    return round(math.tanh(total / 4), 4)


def map_sentiment(score: float) -> str:
    """Map a polarity score to a discrete label using VADER thresholds."""
    if score >= 0.05:
        return "positive"
    elif score <= -0.05:
        return "negative"
    return "neutral"


# ===========================================================================
# SECTION 4 – ENSEMBLE CLASSIFIER (Module 8 – Advanced)
# ===========================================================================

def keyword_vote(text: str) -> str:
    """
    Classifier A: Keyword Overlap.
    Scores each ticket against FAULT_CATEGORIES keyword dictionaries.
    Returns the category with the highest keyword match count.
    """
    lowered = text.lower()
    scores  = {cat: sum(1 for kw in kws if kw in lowered)
               for cat, kws in FAULT_CATEGORIES.items()}
    best    = max(scores, key=scores.get)
    return best if scores[best] > 0 else "general_comment"


def build_tfidf_corpus(docs: list) -> tuple:
    """
    Module 2 – Build TF-IDF vectors for the full document set.

    Returns (tfidf_vectors as list of dicts, idf_weights dict).
    """
    vocab     = Counter()
    tokenised = []
    for doc in docs:
        toks = doc.split()
        tokenised.append(toks)
        vocab.update(set(toks))

    N   = len(docs)
    idf = {w: math.log(N / (1 + cnt)) for w, cnt in vocab.items()}

    vectors = []
    for toks in tokenised:
        tf_c = Counter(toks)
        vec  = {w: (tf_c[w] / len(toks)) * idf[w] for w in tf_c} if toks else {}
        vectors.append(vec)

    return vectors, idf


def build_fault_profiles(corpus: pd.DataFrame, vectors: list) -> dict:
    """
    Construct a mean TF-IDF centroid profile for each fault category.
    Profiles act as reference signatures for cosine similarity classification.
    """
    profiles = defaultdict(lambda: defaultdict(float))
    counts   = defaultdict(int)

    for i, row in corpus.iterrows():
        cat = row["fault_category"]
        counts[cat] += 1
        for w, sc in vectors[i].items():
            profiles[cat][w] += sc

    for cat in profiles:
        n = counts[cat]
        for w in profiles[cat]:
            profiles[cat][w] /= n

    return dict(profiles)


def cosine_sim(v1: dict, v2: dict) -> float:
    """Compute cosine similarity between two TF-IDF sparse vectors."""
    shared = set(v1) & set(v2)
    if not shared:
        return 0.0
    dot  = sum(v1[w] * v2[w] for w in shared)
    mag1 = math.sqrt(sum(x ** 2 for x in v1.values()))
    mag2 = math.sqrt(sum(x ** 2 for x in v2.values()))
    return dot / (mag1 * mag2 + 1e-9)


def tfidf_vote(vec: dict, profiles: dict) -> str:
    """
    Classifier B: TF-IDF Cosine Similarity.
    Returns the category whose centroid profile is most similar to the ticket vector.
    """
    sims = {cat: cosine_sim(vec, prof) for cat, prof in profiles.items()}
    return max(sims, key=sims.get)


def detect_urgency(text: str) -> str:
    """
    Classifier C: Rule-based Urgency Detector.
    Matches urgency keywords to assign Critical / High / Medium / Low priority.
    """
    lowered = text.lower()
    for level, kws in URGENCY_RULES.items():
        if any(kw in lowered for kw in kws):
            return level
    return "low"


def run_ensemble(text: str, vec: dict, profiles: dict) -> dict:
    """
    Core ensemble prediction combining Classifier A (weight 0.4)
    and Classifier B (weight 0.6) via weighted majority vote.
    Priority and sentiment are computed independently.

    Returns a dict with: pred_fault, pred_urgency, polarity_score,
    pred_sentiment, confidence, vote_A, vote_B.
    """
    vote_a = keyword_vote(text)
    vote_b = tfidf_vote(vec, profiles)

    tally = defaultdict(float)
    tally[vote_a] += 0.4
    tally[vote_b] += 0.6
    winner = max(tally, key=tally.get)

    score   = compute_polarity(text)
    label   = map_sentiment(score)
    urgency = detect_urgency(text)
    conf    = round(tally[winner] / sum(tally.values()), 3)

    return {
        "pred_fault"    : winner,
        "pred_urgency"  : urgency,
        "polarity_score": score,
        "pred_sentiment": label,
        "confidence"    : conf,
        "vote_A"        : vote_a,
        "vote_B"        : vote_b,
    }


# ===========================================================================
# SECTION 5 – EVALUATION FRAMEWORK (Module 8)
# ===========================================================================

def evaluate_predictions(corpus: pd.DataFrame) -> dict:
    """
    Compute per-class precision, recall, and F1 for fault category,
    sentiment, and urgency classification. Also computes resolution metrics.
    """
    # ── Fault Category Evaluation ─────────────────────────────────────────
    actual_faults = corpus["fault_category"].tolist()
    pred_faults   = corpus["pred_fault"].tolist()
    fault_classes = sorted(set(actual_faults))

    fault_metrics = {}
    for cls in fault_classes:
        tp = sum(1 for a, p in zip(actual_faults, pred_faults) if a == cls and p == cls)
        fp = sum(1 for a, p in zip(actual_faults, pred_faults) if a != cls and p == cls)
        fn = sum(1 for a, p in zip(actual_faults, pred_faults) if a == cls and p != cls)
        pr = tp / (tp + fp + 1e-9)
        re = tp / (tp + fn + 1e-9)
        f1 = 2 * pr * re / (pr + re + 1e-9)
        fault_metrics[cls] = {
            "precision": round(pr, 3),
            "recall"   : round(re, 3),
            "f1_score" : round(f1, 3),
            "support"  : sum(1 for a in actual_faults if a == cls),
        }

    fault_accuracy = sum(1 for a, p in zip(actual_faults, pred_faults) if a == p) / len(actual_faults)

    # ── Sentiment Evaluation ──────────────────────────────────────────────
    actual_sent = corpus["true_sentiment"].tolist()
    pred_sent   = corpus["pred_sentiment"].tolist()

    sent_metrics = {}
    for cls in ["positive", "negative", "neutral"]:
        tp = sum(1 for a, p in zip(actual_sent, pred_sent) if a == cls and p == cls)
        fp = sum(1 for a, p in zip(actual_sent, pred_sent) if a != cls and p == cls)
        fn = sum(1 for a, p in zip(actual_sent, pred_sent) if a == cls and p != cls)
        pr = tp / (tp + fp + 1e-9)
        re = tp / (tp + fn + 1e-9)
        f1 = 2 * pr * re / (pr + re + 1e-9)
        sent_metrics[cls] = {"precision": round(pr,3), "recall": round(re,3), "f1_score": round(f1,3)}

    sent_accuracy = sum(1 for a, p in zip(actual_sent, pred_sent) if a == p) / len(actual_sent)

    # ── Urgency Evaluation ────────────────────────────────────────────────
    actual_urg  = corpus["urgency_level"].tolist()
    pred_urg    = corpus["pred_urgency"].tolist()
    urg_accuracy = sum(1 for a, p in zip(actual_urg, pred_urg) if a == p) / len(actual_urg)

    # ── Resolution Metrics ────────────────────────────────────────────────
    resolved = corpus[corpus["is_resolved"] == True]
    avg_res  = resolved["resolution_hrs"].mean()
    res_rate = len(resolved) / len(corpus) * 100
    avg_csat = resolved["csat_rating"].mean()

    return {
        "fault_accuracy"  : round(fault_accuracy * 100, 2),
        "fault_metrics"   : fault_metrics,
        "sent_accuracy"   : round(sent_accuracy * 100, 2),
        "sent_metrics"    : sent_metrics,
        "urg_accuracy"    : round(urg_accuracy * 100, 2),
        "avg_resolution"  : round(avg_res, 1),
        "resolution_rate" : round(res_rate, 1),
        "avg_csat"        : round(avg_csat, 2),
    }


def display_evaluation(evals: dict) -> None:
    """Print a formatted evaluation report to console."""
    bar = "=" * 68
    print(f"\n{bar}")
    print("  SUPPORTIQ PLATFORM – EVALUATION REPORT")
    print(bar)
    print(f"  Fault Classification Accuracy : {evals['fault_accuracy']}%")
    print(f"  Sentiment Analysis Accuracy   : {evals['sent_accuracy']}%")
    print(f"  Urgency Detection Accuracy    : {evals['urg_accuracy']}%")
    print(f"  Average Resolution Time       : {evals['avg_resolution']} hours")
    print(f"  Resolution Rate               : {evals['resolution_rate']}%")
    print(f"  Average CSAT Rating           : {evals['avg_csat']} / 5.0")
    print(f"\n  Per-Fault-Category F1 Scores:")
    for cat, m in evals["fault_metrics"].items():
        print(f"    {cat:<22} F1={m['f1_score']:.3f}  P={m['precision']:.3f}  R={m['recall']:.3f}  (n={m['support']})")
    print(f"\n  Per-Sentiment F1 Scores:")
    for lbl, m in evals["sent_metrics"].items():
        print(f"    {lbl:<12} F1={m['f1_score']:.3f}  P={m['precision']:.3f}  R={m['recall']:.3f}")
    print(bar)


# ===========================================================================
# SECTION 6 – TREND DETECTION & ESCALATION ENGINE (Module 5 + 8)
# ===========================================================================

def detect_trends(corpus: pd.DataFrame) -> dict:
    """
    Derive temporal patterns and generate escalation alerts.

    Outputs: monthly volume, hourly distribution, per-category
    negative ratios, channel KPIs, and automated alert messages.
    """
    tmp = corpus.copy()
    tmp["month"]  = pd.to_datetime(tmp["submitted_at"]).dt.to_period("M").astype(str)
    tmp["week"]   = pd.to_datetime(tmp["submitted_at"]).dt.isocalendar().week
    tmp["hour"]   = pd.to_datetime(tmp["submitted_at"]).dt.hour

    monthly_vol  = tmp.groupby("month").size()
    monthly_cats = tmp.groupby(["month", "fault_category"]).size().unstack(fill_value=0)
    hourly_vol   = tmp.groupby("hour").size()
    peak_hour    = int(hourly_vol.idxmax())

    neg_ratios = (
        tmp[tmp["pred_sentiment"] == "negative"].groupby("fault_category").size() /
        tmp.groupby("fault_category").size()
    ).sort_values(ascending=False)

    alerts = []
    for cat, ratio in neg_ratios.items():
        if ratio > 0.60:
            alerts.append(f"ALERT: '{cat}' — {ratio*100:.1f}% negative. Escalate to senior management now.")
        elif ratio > 0.40:
            alerts.append(f"WARNING: '{cat}' — {ratio*100:.1f}% negative. Assign dedicated resolution team.")

    channel_kpis = tmp.groupby("channel").agg(
        total_tickets = ("ticket_ref",  "count"),
        neg_ratio     = ("pred_sentiment", lambda x: (x == "negative").mean()),
        avg_csat      = ("csat_rating", "mean"),
    ).round(3)

    return {
        "monthly_vol"  : monthly_vol,
        "monthly_cats" : monthly_cats,
        "hourly_vol"   : hourly_vol,
        "peak_hour"    : peak_hour,
        "neg_ratios"   : neg_ratios,
        "alerts"       : alerts,
        "channel_kpis" : channel_kpis,
    }


# ===========================================================================
# SECTION 7 – ROI IMPACT CALCULATOR (Module 8)
# ===========================================================================

def compute_roi(corpus: pd.DataFrame, evals: dict) -> dict:
    """
    Quantify the business ROI of deploying SupportIQ vs manual ticket handling.

    Benchmarks:
      Manual triage time   : 9 min/ticket (categorisation + urgency)
      Automated triage time: 0.4 min/ticket
      Agent cost           : $28/hour
    """
    monthly_vol       = len(corpus) / 12
    manual_min        = 9
    auto_min          = 0.4
    agent_hourly_cost = 28

    manual_monthly  = (monthly_vol * manual_min / 60) * agent_hourly_cost
    auto_monthly    = (monthly_vol * auto_min   / 60) * agent_hourly_cost
    saving_monthly  = manual_monthly - auto_monthly
    saving_annual   = saving_monthly * 12

    critical_count  = len(corpus[corpus["urgency_level"] == "critical"])
    escalation_pct  = critical_count / len(corpus) * 100

    return {
        "monthly_volume"  : round(monthly_vol),
        "manual_monthly"  : round(manual_monthly, 2),
        "auto_monthly"    : round(auto_monthly, 2),
        "saving_monthly"  : round(saving_monthly, 2),
        "saving_annual"   : round(saving_annual, 2),
        "time_saved_pct"  : round((1 - auto_min / manual_min) * 100, 1),
        "critical_tickets": critical_count,
        "escalation_pct"  : round(escalation_pct, 1),
        "resolution_rate" : evals["resolution_rate"],
        "avg_csat"        : evals["avg_csat"],
    }


def display_roi(roi: dict) -> None:
    """Print the ROI report to console."""
    bar = "=" * 68
    print(f"\n{bar}")
    print("  SUPPORTIQ PLATFORM – BUSINESS ROI REPORT")
    print(bar)
    print(f"  Monthly Ticket Volume         : {roi['monthly_volume']}")
    print(f"  Manual Processing Cost/Month  : ${roi['manual_monthly']:,.2f}")
    print(f"  Automated Processing Cost/Month: ${roi['auto_monthly']:,.2f}")
    print(f"  Monthly Savings               : ${roi['saving_monthly']:,.2f}")
    print(f"  Annual Savings                : ${roi['saving_annual']:,.2f}")
    print(f"  Processing Time Reduction     : {roi['time_saved_pct']}%")
    print(f"  Critical Tickets Auto-Flagged : {roi['critical_tickets']}")
    print(f"  Escalation Rate               : {roi['escalation_pct']}%")
    print(f"  Resolution Rate               : {roi['resolution_rate']}%")
    print(f"  Average CSAT Rating           : {roi['avg_csat']} / 5.0")
    print(bar)


# ===========================================================================
# SECTION 8 – 12-PANEL ANALYTICS DASHBOARD
# ===========================================================================

HUE = {
    "positive": "#27AE60", "negative": "#C0392B", "neutral":  "#7F8C8D",
    "critical": "#922B21", "high":     "#E67E22", "medium":   "#D4AC0D", "low": "#27AE60",
    "blue":     "#2471A3", "purple":   "#7D3C98", "teal":     "#117A65", "dark": "#1A252F",
}


def render_dashboard(corpus: pd.DataFrame, evals: dict,
                     roi: dict, trends: dict) -> None:
    """
    Compose all analytics into a 12-panel dashboard.
    Saved to: supportiq_dashboard.png
    """
    print("  [Dashboard] Rendering 12-panel dashboard ...")
    fig = plt.figure(figsize=(24, 32))
    fig.suptitle(
        "SupportIQ – Intelligent Customer Service Analytics Platform\n"
        "IHC SMT Module 8 Capstone | Samsung Brand | 1,000 Support Tickets",
        fontsize=16, fontweight="bold", y=0.99,
    )

    gs   = gridspec.GridSpec(4, 3, figure=fig, hspace=0.52, wspace=0.40)
    axes = [fig.add_subplot(gs[r, c]) for r in range(4) for c in range(3)]
    ax1, ax2, ax3, ax4, ax5, ax6, ax7, ax8, ax9, ax10, ax11, ax12 = axes

    acc_labels = ["Fault\nAccuracy", "Sentiment\nAccuracy", "Urgency\nAccuracy"]
    acc_vals   = [evals["fault_accuracy"], evals["sent_accuracy"], evals["urg_accuracy"]]
    bars1 = ax1.bar(acc_labels, acc_vals,
                    color=[HUE["blue"], HUE["teal"], HUE["purple"]],
                    edgecolor="white", width=0.5)
    for b, v in zip(bars1, acc_vals):
        ax1.text(b.get_x() + b.get_width()/2, b.get_height() - 5,
                 f"{v}%", ha="center", va="top", fontweight="bold",
                 color="white", fontsize=11)
    ax1.axhline(85, color="red", linestyle="--", linewidth=1.5, label="Target 85%")
    ax1.set_ylim(0, 110)
    ax1.set_title("Model Accuracy Overview", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Accuracy (%)")
    ax1.legend(fontsize=8)

    cat_counts = corpus["fault_category"].value_counts()
    ax2.barh(cat_counts.index, cat_counts.values, color=HUE["blue"],
             edgecolor="white", alpha=0.85)
    ax2.set_title("Tickets by Fault Category", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Count")
    for i, v in enumerate(cat_counts.values):
        ax2.text(v + 1, i, str(v), va="center", fontsize=8)

    urg_counts = corpus["pred_urgency"].value_counts().reindex(
        ["critical","high","medium","low"], fill_value=0)
    ax3.pie(urg_counts.values,
            labels=[f"{u.capitalize()}\n({v})" for u, v in zip(urg_counts.index, urg_counts.values)],
            colors=[HUE[u] for u in urg_counts.index],
            autopct="%1.1f%%", startangle=90,
            wedgeprops=dict(edgecolor="white", linewidth=2))
    ax3.set_title("Urgency Level Distribution", fontsize=12, fontweight="bold")

    sent_by_cat = (corpus.groupby(["fault_category", "pred_sentiment"])
                   .size().unstack(fill_value=0)
                   .reindex(columns=["positive","negative","neutral"], fill_value=0))
    bottom = pd.Series([0] * len(sent_by_cat), index=sent_by_cat.index)
    for s in ["positive","negative","neutral"]:
        if s in sent_by_cat.columns:
            ax4.bar(sent_by_cat.index, sent_by_cat[s], bottom=bottom,
                    color=HUE[s], label=s.capitalize(), edgecolor="white", linewidth=0.5)
            bottom += sent_by_cat[s]
    ax4.set_title("Sentiment by Fault Category", fontsize=12, fontweight="bold")
    ax4.set_ylabel("Ticket Count")
    ax4.legend(fontsize=8)
    ax4.tick_params(axis="x", rotation=30)

    ch_kpi = trends["channel_kpis"].sort_values("total_tickets", ascending=False)
    ax5.bar(ch_kpi.index, ch_kpi["total_tickets"], color=HUE["teal"],
            edgecolor="white", alpha=0.85)
    ax5b = ax5.twinx()
    ax5b.plot(ch_kpi.index, ch_kpi["neg_ratio"] * 100, color=HUE["negative"],
              marker="o", linewidth=2, markersize=6, label="Neg Ratio %")
    ax5.set_title("Channel Performance", fontsize=12, fontweight="bold")
    ax5.set_ylabel("Total Tickets")
    ax5b.set_ylabel("Negative Ratio (%)", color=HUE["negative"])
    ax5b.legend(fontsize=8, loc="upper right")
    ax5.tick_params(axis="x", rotation=20)

    roi_lbl  = ["Manual\n(Monthly)", "Automated\n(Monthly)", "Savings\n(Monthly)"]
    roi_vals = [roi["manual_monthly"], roi["auto_monthly"], roi["saving_monthly"]]
    roi_cols = [HUE["negative"], HUE["blue"], HUE["positive"]]
    bars6 = ax6.bar(roi_lbl, roi_vals, color=roi_cols, edgecolor="white", width=0.5)
    for b, v in zip(bars6, roi_vals):
        ax6.text(b.get_x() + b.get_width()/2, b.get_height() + 3,
                 f"${v:,.0f}", ha="center", fontweight="bold", fontsize=10)
    ax6.set_title(f"ROI Analysis\n(Annual Savings: ${roi['saving_annual']:,.0f})",
                  fontsize=12, fontweight="bold")
    ax6.set_ylabel("Cost (USD)")

    cats = list(evals["fault_metrics"].keys())
    f1s  = [evals["fault_metrics"][c]["f1_score"] for c in cats]
    ax7.barh(cats, f1s, color=HUE["purple"], edgecolor="white", alpha=0.85)
    ax7.axvline(0.85, color="red", linestyle="--", linewidth=1.5, label="Target F1=0.85")
    ax7.set_xlim(0, 1.1)
    ax7.set_title("F1 Score by Fault Category", fontsize=12, fontweight="bold")
    ax7.set_xlabel("F1 Score")
    ax7.legend(fontsize=8)
    for i, v in enumerate(f1s):
        ax7.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=8)

    res_df = corpus[corpus["is_resolved"] == True]
    urg_order = ["critical","high","medium","low"]
    box_data  = [res_df[res_df["urgency_level"] == u]["resolution_hrs"].dropna().tolist()
                 for u in urg_order]
    ax8.boxplot(box_data, labels=[u.capitalize() for u in urg_order],
                patch_artist=True,
                boxprops=dict(facecolor=HUE["blue"], alpha=0.6),
                medianprops=dict(color="red", linewidth=2))
    ax8.set_title("Resolution Time by Urgency Level (hours)", fontsize=12, fontweight="bold")
    ax8.set_ylabel("Hours to Resolve")

    csat_data   = corpus[corpus["csat_rating"].notna()]["csat_rating"]
    csat_counts = csat_data.value_counts().sort_index()
    csat_cols   = [HUE["negative"], HUE["negative"], HUE["neutral"],
                   HUE["positive"], HUE["positive"]][:len(csat_counts)]
    ax9.bar(csat_counts.index.astype(str), csat_counts.values,
            color=csat_cols, edgecolor="white")
    ax9.set_title(f"CSAT Rating Distribution\n(Avg: {roi['avg_csat']:.2f}/5.0)",
                  fontsize=12, fontweight="bold")
    ax9.set_xlabel("CSAT Rating")
    ax9.set_ylabel("Count")

    hourly = trends["hourly_vol"]
    ax10.plot(hourly.index, hourly.values, color=HUE["blue"],
              linewidth=2.5, marker="o", markersize=4)
    ax10.fill_between(hourly.index, hourly.values, alpha=0.18, color=HUE["blue"])
    ax10.axvline(trends["peak_hour"], color="red", linestyle="--",
                 linewidth=1.5, label=f"Peak: {trends['peak_hour']}:00")
    ax10.set_title("Ticket Volume by Hour of Day", fontsize=12, fontweight="bold")
    ax10.set_xlabel("Hour")
    ax10.set_ylabel("Ticket Count")
    ax10.legend(fontsize=9)

    ax11.hist(corpus["polarity_score"], bins=35, color=HUE["dark"],
              edgecolor="white", alpha=0.82)
    ax11.axvline(0.05,  color=HUE["positive"], linestyle="--", linewidth=1.5)
    ax11.axvline(-0.05, color=HUE["negative"], linestyle="--", linewidth=1.5)
    mean_sc = corpus["polarity_score"].mean()
    ax11.axvline(mean_sc, color="orange", linewidth=2, label=f"Mean ({mean_sc:.3f})")
    ax11.set_title("Polarity Score Distribution", fontsize=12, fontweight="bold")
    ax11.set_xlabel("Polarity Score")
    ax11.set_ylabel("Frequency")
    ax11.legend(fontsize=8)

    monthly = trends["monthly_vol"]
    ax12.plot(monthly.index, monthly.values, color=HUE["teal"],
              linewidth=2.5, marker="s", markersize=5)
    ax12.fill_between(monthly.index, monthly.values, alpha=0.15, color=HUE["teal"])
    ax12.set_title("Monthly Ticket Volume Trend (2024)", fontsize=12, fontweight="bold")
    ax12.set_xlabel("Month")
    ax12.set_ylabel("Ticket Count")
    ax12.tick_params(axis="x", rotation=30)

    out = "supportiq_dashboard.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"  [Dashboard] Saved → {out}")
    plt.close()


# ===========================================================================
# SECTION 9 – OUTPUT EXPORT
# ===========================================================================

def export_all(corpus: pd.DataFrame, evals: dict, roi: dict) -> None:
    """Export the scored corpus to CSV and analytics summary to JSON."""
    save_cols = [
        "ticket_ref", "channel", "device", "handler", "raw_text",
        "submitted_at", "fault_category", "urgency_level", "true_sentiment",
        "is_resolved", "resolution_hrs", "csat_rating",
        "pred_fault", "pred_urgency", "pred_sentiment", "polarity_score", "confidence",
    ]
    corpus[save_cols].to_csv("supportiq_results.csv", index=False)
    summary = {"evaluation": evals, "roi": roi}
    with open("supportiq_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2, default=str)
    print("  [Export] supportiq_results.csv saved.")
    print("  [Export] supportiq_summary.json saved.")


# ===========================================================================
# MAIN PIPELINE
# ===========================================================================

def main():
    header = "=" * 68
    print(header)
    print("  IHC SMT MODULE 8 – SUPPORTIQ CAPSTONE PROJECT")
    print("  Intelligent Customer Service Analytics Platform")
    print("  Brand: Samsung | Course Capstone")
    print(header)

    print("\n[STEP 1] Building ticket corpus (1,000 tickets) ...")
    corpus = build_ticket_corpus(total=1000)

    print("\n[STEP 2] Running text cleaning pipeline ...")
    corpus["clean_text"] = corpus["raw_text"].apply(scrub_text)
    avg_toks = corpus["clean_text"].apply(lambda x: len(x.split())).mean()
    print(f"  [INFO] Cleaning complete. Mean tokens/ticket: {avg_toks:.1f}")

    print("\n[STEP 3] Building TF-IDF vectors ...")
    vectors, idf = build_tfidf_corpus(corpus["clean_text"].tolist())
    profiles     = build_fault_profiles(corpus, vectors)
    print(f"  [INFO] TF-IDF ready. Vocabulary: {len(idf)} terms.")

    print("\n[STEP 4] Running ensemble classifier ...")
    preds = [run_ensemble(row["raw_text"], vectors[i], profiles)
             for i, row in corpus.iterrows()]
    corpus = pd.concat([corpus, pd.DataFrame(preds)], axis=1)
    print(f"  [INFO] Ensemble classification complete: {len(corpus)} tickets.")

    print("\n[STEP 5] Evaluating model performance ...")
    evals = evaluate_predictions(corpus)
    display_evaluation(evals)

    print("\n[STEP 6] Detecting trends and generating escalation alerts ...")
    trends = detect_trends(corpus)
    print(f"  [INFO] Peak ticket hour: {trends['peak_hour']}:00")
    print(f"\n  Escalation Alerts Generated:")
    for alert in trends["alerts"]:
        print(f"    >> {alert}")

    print("\n[STEP 7] Computing business ROI ...")
    roi = compute_roi(corpus, evals)
    display_roi(roi)

    print("\n[STEP 8] Rendering 12-panel dashboard ...")
    render_dashboard(corpus, evals, roi, trends)

    print("\n[STEP 9] Exporting outputs ...")
    export_all(corpus, evals, roi)

    print(f"\n{header}")
    print("  SUPPORTIQ PIPELINE COMPLETE. Output files:")
    print("    supportiq_dashboard.png")
    print("    supportiq_results.csv")
    print("    supportiq_summary.json")
    print(header)


if __name__ == "__main__":
    main()
