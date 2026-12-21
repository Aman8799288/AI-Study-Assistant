"""
AI-Powered Study Assistant / Educational Chatbot
------------------------------------------------
A Streamlit app that combines Retrieval-Augmented Generation (RAG) with an LLM.

Features
  1. Chat Q&A      - answers study questions using the most relevant rows of study_data.csv
  2. Quiz mode     - generates multiple-choice questions on a chosen subject
  3. Notes summary - summarizes pasted study notes

Modes
  * AI mode      : if GEMINI_API_KEY is set, Google Gemini writes the answers, quizzes and summaries.
  * Offline mode : with no key, the app still works using TF-IDF retrieval and extractive summaries.

Run:  streamlit run app.py
"""

import json
import os
import random
import re

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()  # reads GEMINI_API_KEY from a local .env file (never commit this file)

DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "study_data.csv")
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")  # override with GEMINI_MODEL in .env if Google retires it
MIN_SIMILARITY = 0.08  # below this score, a question is treated as "not in knowledge base"


# --------------------------------------------------------------------------- #
# 1. Data loading and retrieval
# --------------------------------------------------------------------------- #
@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    """Load the knowledge base CSV and drop empty rows."""
    df = pd.read_csv(path).dropna(subset=["question", "answer"]).reset_index(drop=True)
    df["text"] = df["subject"] + " " + df["topic"] + " " + df["question"] + " " + df["answer"]
    return df


@st.cache_resource
def build_index(texts: tuple):
    """Fit a TF-IDF vectorizer on the knowledge base."""
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 1))
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix


def retrieve(query: str, df: pd.DataFrame, subject: str = "All", top_k: int = 3) -> pd.DataFrame:
    """Return the top_k most relevant rows for the query, with a 'score' column."""
    vectorizer, matrix = build_index(tuple(df["text"]))
    scores = cosine_similarity(vectorizer.transform([query]), matrix).ravel()
    result = df.copy()
    result["score"] = scores
    if subject != "All":
        result = result[result["subject"] == subject]
    result = result.sort_values("score", ascending=False).head(top_k)
    return result[result["score"] >= MIN_SIMILARITY]


# --------------------------------------------------------------------------- #
# 2. LLM helper (Google Gemini) - optional
# --------------------------------------------------------------------------- #
def get_api_key() -> str:
    return st.session_state.get("api_key") or os.getenv("GEMINI_API_KEY", "")


def call_llm(prompt: str) -> str | None:
    """Send a prompt to Gemini. Returns None when no key is set or the call fails."""
    key = get_api_key()
    if not key:
        return None
    st.session_state["llm_error"] = ""
    try:
        from google import genai

        client = genai.Client(api_key=key)
        response = client.models.generate_content(model=MODEL_NAME, contents=prompt)
        return response.text
    except Exception as exc:  # network error, bad key, quota, ...
        st.session_state["llm_error"] = str(exc)
        return None


# --------------------------------------------------------------------------- #
# 3. Feature: chat answers
# --------------------------------------------------------------------------- #
def answer_question(question: str, df: pd.DataFrame, subject: str, history: list) -> str:
    hits = retrieve(question, df, subject)

    # ---- AI mode: RAG prompt -------------------------------------------------
    context = "\n".join(f"- Q: {r.question}\n  A: {r.answer}" for r in hits.itertuples())
    chat_so_far = "\n".join(f"{m['role'].title()}: {m['content']}" for m in history[-6:])
    prompt = (
        "You are a friendly, patient tutor for students. Explain simply, use a short example "
        "when helpful, and keep the answer under 150 words.\n"
        "Use the study notes below when they are relevant. If they do not cover the question, "
        "answer from general knowledge and say so.\n\n"
        f"Study notes:\n{context or '(none found)'}\n\n"
        f"Conversation so far:\n{chat_so_far}\n\n"
        f"Student question: {question}"
    )
    reply = call_llm(prompt)
    if reply:
        return reply

    # ---- Offline mode: answer straight from the knowledge base ---------------
    if hits.empty:
        if get_api_key():
            return "I could not find that in my study notes, and the AI call failed. See the error in the sidebar."
        return (
            "I could not find that in my study notes. Try rephrasing, pick a different subject "
            "in the sidebar, or add a Gemini API key to let the AI answer any question."
        )
    best = hits.iloc[0]
    answer = f"**{best['question']}**\n\n{best['answer']}"
    others = hits.iloc[1:]
    others = others[others["score"] >= 0.2]  # only show clearly related topics
    if not others.empty:
        answer += "\n\n*Related topics:* " + "; ".join(others["question"])
    return answer


# --------------------------------------------------------------------------- #
# 4. Feature: quiz generator
# --------------------------------------------------------------------------- #
def _offline_quiz(df: pd.DataFrame, subject: str, n: int) -> list[dict]:
    """Build MCQs from the dataset: the correct answer plus 3 answers from other rows."""
    pool = df if subject == "All" else df[df["subject"] == subject]
    n = min(n, len(pool))
    questions = []
    for _, row in pool.sample(n, random_state=random.randint(0, 9999)).iterrows():
        distractor_pool = df[(df["answer"] != row["answer"])]
        same_subject = distractor_pool[distractor_pool["subject"] == row["subject"]]
        source = same_subject if len(same_subject) >= 3 else distractor_pool
        wrong = source["answer"].sample(3, random_state=random.randint(0, 9999)).tolist()
        options = wrong + [row["answer"]]
        random.shuffle(options)
        questions.append(
            {
                "question": row["question"],
                "options": options,
                "answer": options.index(row["answer"]),
                "explanation": row["answer"],
            }
        )
    return questions


def generate_quiz(df: pd.DataFrame, subject: str, n: int) -> list[dict]:
    """Ask the LLM for MCQs as JSON; fall back to the offline quiz if that fails."""
    if get_api_key():
        notes = df if subject == "All" else df[df["subject"] == subject]
        sample = notes.sample(min(10, len(notes)))
        material = "\n".join(f"- {r.question} {r.answer}" for r in sample.itertuples())
        prompt = (
            f"Create {n} multiple-choice questions for a student on '{subject}', based on these notes:\n"
            f"{material}\n\n"
            "Return ONLY a JSON list. Each item must have: \"question\" (string), "
            "\"options\" (list of exactly 4 strings), \"answer\" (index 0-3 of the correct option), "
            "\"explanation\" (one sentence)."
        )
        raw = call_llm(prompt)
        if raw:
            try:
                match = re.search(r"\[.*\]", raw, re.DOTALL)
                quiz = json.loads(match.group(0))
                if quiz and all({"question", "options", "answer", "explanation"} <= q.keys() for q in quiz):
                    return quiz[:n]
            except (json.JSONDecodeError, AttributeError):
                pass  # fall through to offline quiz
    return _offline_quiz(df, subject, n)


# --------------------------------------------------------------------------- #
# 5. Feature: notes summarizer
# --------------------------------------------------------------------------- #
def _extractive_summary(text: str, max_sentences: int = 3) -> str:
    """Pick the highest-scoring sentences using TF-IDF, kept in their original order."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if len(s.split()) > 3]
    if len(sentences) <= max_sentences:
        return " ".join(sentences) or text
    matrix = TfidfVectorizer(stop_words="english").fit_transform(sentences)
    scores = matrix.sum(axis=1).A1
    top = sorted(scores.argsort()[-max_sentences:])
    return " ".join(sentences[i] for i in top)


def summarize_notes(text: str) -> str:
    prompt = (
        "Summarize the following study notes for a student as 4-5 short bullet points, "
        "then add one line starting with 'Key term:' naming the most important concept.\n\n" + text
    )
    return call_llm(prompt) or _extractive_summary(text)


# --------------------------------------------------------------------------- #
# 6. Streamlit user interface
# --------------------------------------------------------------------------- #
def render_sidebar(df: pd.DataFrame) -> str:
    st.sidebar.title("📚 Study Assistant")
    subject = st.sidebar.selectbox("Subject", ["All"] + sorted(df["subject"].unique()))

    key_input = st.sidebar.text_input(
        "Gemini API key (optional)", type="password", help="Leave empty to use offline mode."
    )
    if key_input:
        st.session_state["api_key"] = key_input

    mode = "🟢 AI mode (Gemini)" if get_api_key() else "🟡 Offline mode (no API key)"
    st.sidebar.caption(f"Current mode: {mode}")
    st.sidebar.caption(f"Knowledge base: {len(df)} Q&A entries")

    if st.sidebar.button("Clear chat"):
        st.session_state["messages"] = []
        st.rerun()
    return subject


def chat_tab(df: pd.DataFrame, subject: str):
    st.subheader("Ask a question")
    messages = st.session_state.setdefault("messages", [])
    history_box = st.container()  # conversation is drawn here, above the input form

    with st.form("chat_form", clear_on_submit=True):
        question = st.text_input("Your question", placeholder="Type your study question here...")
        submitted = st.form_submit_button("Ask", type="primary")

    if submitted and question.strip():
        messages.append({"role": "user", "content": question.strip()})
        with st.spinner("Thinking..."):
            reply = answer_question(question.strip(), df, subject, messages[:-1])
        messages.append({"role": "assistant", "content": reply})
    elif submitted:
        st.warning("Please type a question first.")

    with history_box:
        if not messages:
            st.info("Try: *What is overfitting?*  \u2022  *Explain photosynthesis*  \u2022  *What is RAG?*")
        for m in messages:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])


def quiz_tab(df: pd.DataFrame, subject: str):
    st.subheader("Quiz yourself")
    n = st.slider("Number of questions", 3, 10, 5)

    if st.button("Generate quiz", type="primary"):
        st.session_state["quiz"] = generate_quiz(df, subject, n)
        st.session_state["quiz_submitted"] = False
        for k in [k for k in st.session_state if k.startswith("q_")]:
            del st.session_state[k]

    quiz = st.session_state.get("quiz")
    if not quiz:
        st.caption("Choose a subject in the sidebar, then click 'Generate quiz'.")
        return

    for i, q in enumerate(quiz):
        st.markdown(f"**Q{i + 1}. {q['question']}**")
        st.radio("Choose one:", q["options"], index=None, key=f"q_{i}", label_visibility="collapsed")

    if st.button("Submit answers"):
        st.session_state["quiz_submitted"] = True

    if st.session_state.get("quiz_submitted"):
        score = 0
        for i, q in enumerate(quiz):
            chosen = st.session_state.get(f"q_{i}")
            correct = q["options"][q["answer"]]
            if chosen == correct:
                score += 1
                st.success(f"Q{i + 1}: Correct ✅")
            else:
                st.error(f"Q{i + 1}: Wrong ❌  — Correct answer: {correct}")
        st.metric("Your score", f"{score} / {len(quiz)}")


def summary_tab():
    st.subheader("Summarize your notes")
    text = st.text_area("Paste your study notes here", height=220)
    if st.button("Summarize", type="primary"):
        if len(text.split()) < 20:
            st.warning("Please paste at least 20 words of notes.")
        else:
            with st.spinner("Summarizing..."):
                st.markdown("### Summary")
                st.markdown(summarize_notes(text))


def main():
    st.set_page_config(page_title="AI Study Assistant", page_icon="📚", layout="wide")
    st.title("📚 AI-Powered Study Assistant")
    st.caption("Ask questions, take quizzes and summarize notes — powered by RAG + Generative AI.")

    try:
        df = load_data(DATA_FILE)
    except FileNotFoundError:
        st.error("study_data.csv not found. Keep it in the same folder as app.py.")
        st.stop()

    subject = render_sidebar(df)
    tab1, tab2, tab3 = st.tabs(["💬 Chat", "📝 Quiz", "📄 Summarizer"])
    with tab1:
        chat_tab(df, subject)
    with tab2:
        quiz_tab(df, subject)
    with tab3:
        summary_tab()

    # Drawn last so an error from this run's AI call appears immediately
    if st.session_state.get("llm_error"):
        st.sidebar.warning("The last AI call failed, so offline mode was used.")
        st.sidebar.code(st.session_state["llm_error"][:600], language=None)


if __name__ == "__main__":
    main()