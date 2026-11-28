import json
import math
import re
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="SMS Spam Detector", page_icon="📩", layout="centered")

TOKEN_PATTERN = re.compile(r"(?u)\b\w\w+\b")      # the same word pattern scikit-learn uses

EXAMPLES = [
    "Congratulations! You have won a FREE iPhone. Call 09061701461 now to claim your prize.",
    "URGENT! Your account has been selected for a cash reward. Text WIN to 80082",
    "Hey, are we still meeting at the library at 5? I will bring the notes.",
    "Ok see you at dinner tonight, mom is making biryani",
]


@st.cache_resource
def load_model():
    with open(Path(__file__).parent / "model.json", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_pipeline():
    """Load the saved scikit-learn pipeline. Returns None if it cannot be loaded here."""
    try:
        import joblib
        return joblib.load(Path(__file__).parent / "spam_model.pkl")
    except Exception:
        return None


MODEL = load_model()
PIPELINE = load_pipeline()
ENGINE = "scikit-learn pipeline (spam_model.pkl)" if PIPELINE is not None else "exported weights (model.json)"
STOP_WORDS = set(MODEL["stop_words"])
WEIGHTS = MODEL["weights"]            # word -> [idf, classifier weight]


def score_message(text):
    """Spam decision value. Positive = spam. Word contributions come from the exported weights."""
    tokens = [t for t in TOKEN_PATTERN.findall(text.lower()) if t not in STOP_WORDS]
    counts = {}
    for i, token in enumerate(tokens):
        terms = [token] + ([token + " " + tokens[i + 1]] if i + 1 < len(tokens) else [])
        for term in terms:
            if term in WEIGHTS:
                counts[term] = counts.get(term, 0) + 1

    tfidf = {term: (1 + math.log(c)) * WEIGHTS[term][0] for term, c in counts.items()}
    norm = math.sqrt(sum(v * v for v in tfidf.values()))

    decision = MODEL["intercept"]
    contributions = {}
    if norm > 0:
        for term, value in tfidf.items():
            contributions[term] = WEIGHTS[term][1] * value / norm
        decision += sum(contributions.values())

    if PIPELINE is not None:                      # the saved model makes the final decision
        try:
            decision = float(PIPELINE.decision_function([text])[0])
        except Exception:
            pass                                  # keep the model.json result

    return {
        "decision": decision,
        "spam_score": 1 / (1 + math.exp(-decision)),
        "contributions": contributions,
        "known_terms": len(counts),
    }


# ---------- session state and callbacks ----------
if "msg" not in st.session_state:
    st.session_state.msg = ""
    st.session_state.checked = False


def run_check():
    st.session_state.checked = True


def use_example(text):
    st.session_state.msg = text
    st.session_state.checked = True


def clear_all():
    st.session_state.msg = ""
    st.session_state.checked = False


# ---------- page ----------
st.title("📩 SMS Spam Detector")
st.write("Paste an SMS message and the model tells you whether it looks like spam.")

st.text_area("SMS message", key="msg", height=140,
             placeholder="Type or paste an SMS message here...")

left, right = st.columns([1, 1])
left.button("Check message", type="primary", on_click=run_check, use_container_width=True)
right.button("Clear", on_click=clear_all, use_container_width=True)

st.caption("Try an example:")
for i, example in enumerate(EXAMPLES):
    label = example if len(example) <= 70 else example[:70] + "..."
    st.button(label, key=f"example_{i}", on_click=use_example, args=(example,))

message = st.session_state.msg.strip()
if st.session_state.checked:
    if not message:
        st.warning("Please type or paste an SMS message first.")
    else:
        result = score_message(message)
        is_spam = result["decision"] > 0
        percent = round(result["spam_score"] * 100)

        st.divider()
        if is_spam:
            st.error("**SPAM**")
        else:
            st.success("**NOT SPAM** (looks like a normal message)")
        st.progress(percent / 100, text=f"Spam score: {percent}%")

        ranked = sorted(result["contributions"].items(), key=lambda kv: kv[1], reverse=True)
        towards_spam = [t for t, v in ranked if v > 0][:5]
        towards_ham = [t for t, v in reversed(ranked) if v < 0][:5]

        col_spam, col_ham = st.columns(2)
        with col_spam:
            st.markdown("**Words pushing towards spam**")
            st.write(", ".join(towards_spam) if towards_spam else "None found")
        with col_ham:
            st.markdown("**Words pushing towards normal**")
            st.write(", ".join(towards_ham) if towards_ham else "None found")

        if result["known_terms"] == 0:
            st.info("None of the words in this message are known to the model, "
                    "so the result is only its default guess.")
        else:
            st.caption("The score is a confidence value from the model, not an exact probability.")

st.divider()
about = (f"Model: {MODEL['model']} with TF-IDF features, trained on {MODEL['n_messages']} unique SMS "
         f"messages ({MODEL['n_terms']} words and word pairs)")
if MODEL.get("holdout_f1"):
    about += f". Spam F1-score on unseen test messages: {MODEL['holdout_f1']}"
st.caption(about + f". Prediction engine: {ENGINE}. For learning purposes only.")