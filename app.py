# Simple AI Text Assistant - Streamlit app using Groq
# Run locally:  streamlit run app.py

import json
import time

import pandas as pd
import streamlit as st
from groq import Groq

# ---------- Settings ----------
DEFAULT_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.6-27b",
]

# Each agent is just a different instruction for the AI
AGENTS = {
    "General Assistant": "Answer the user's question clearly and accurately.",
    "Summarizer": "Summarize the user's text in a few short bullet points.",
    "Grammar Fixer": "Correct the grammar and spelling. Show the corrected text, then list the changes.",
    "Writer": "Reply to or write the requested text in a helpful, natural way.",
    "Data Analyst": "Analyse any numbers or data in the user's text. Explain trends and key figures.",
    "Code Helper": "Help with programming. Explain code, find bugs and give corrected code.",
}


# ---------- Helper functions ----------
def detect_input_type(text):
    """Guess what kind of text the user typed."""
    text = text.strip()
    words = text.split()
    first_word = words[0].lower()

    if "\n" in text:
        return "Multiple Lines"
    if text.endswith("?") or first_word in ("what", "why", "how", "when", "where", "who", "which"):
        return "Question"
    if first_word in ("write", "explain", "list", "create", "give", "make", "translate", "summarize"):
        return "Instruction"
    if len(words) <= 4:
        return "Topic"
    if text.count(".") >= 2:
        return "Paragraph"
    return "Sentence"


def verify_api_key(api_key):
    """Check the key with Groq. Returns (True, list of models) or (False, error message)."""
    try:
        models = Groq(api_key=api_key).models.list()
        skip = ("whisper", "tts", "guard", "orpheus", "playai", "distil")  # not chat models
        names = sorted(m.id for m in models.data if not any(s in m.id for s in skip))
        return True, names
    except Exception as e:
        return False, str(e)


def call_ai(client, messages, model, max_tokens=1500, json_mode=False):
    """One call to the AI. Tries the chosen model first, then the others."""
    models = [model] + [m for m in st.session_state.models if m != model]
    errors = []
    for m in models:
        try:
            extra = {"response_format": {"type": "json_object"}} if json_mode else {}
            response = client.chat.completions.create(
                model=m, messages=messages, max_tokens=max_tokens, **extra
            )
            return response.choices[0].message.content, m, response.usage
        except Exception as e:
            errors.append(f"{m}: {e}")
    raise RuntimeError("All models failed:\n\n" + "\n\n".join(errors))


def make_summary(client, text, model):
    messages = [
        {"role": "system", "content": "Summarize the text in 1-2 short sentences."},
        {"role": "user", "content": text},
    ]
    return call_ai(client, messages, model, max_tokens=800)[0]


def make_chart_data(client, question, answer, model):
    """Ask the AI to pull numbers out of the text as JSON. Returns a dict or None."""
    messages = [
        {"role": "system", "content": (
            "Find numeric data in the text that can be shown as a chart. "
            'Reply with JSON only: {"title": "...", "type": "bar" or "line", '
            '"labels": ["..."], "values": [numbers]}. '
            'If there is no numeric data, reply {"labels": [], "values": []}.'
        )},
        {"role": "user", "content": f"Question:\n{question}\n\nAnswer:\n{answer}"},
    ]
    raw = call_ai(client, messages, model, max_tokens=1000, json_mode=True)[0]
    data = json.loads(raw)
    if data.get("labels") and len(data["labels"]) == len(data.get("values", [])):
        return data
    return None


def show_chart(data):
    st.markdown(f"**📊 {data.get('title', 'Chart')}**")
    df = pd.DataFrame({"value": data["values"]}, index=data["labels"])
    if data.get("type") == "line":
        st.line_chart(df)
    else:
        st.bar_chart(df)


def show_extras(msg, debug):
    """Show the summary, chart and debug info saved with an assistant message."""
    if msg.get("summary"):
        st.info(f"**Summary:** {msg['summary']}")
    if msg.get("chart"):
        show_chart(msg["chart"])
    if debug and msg.get("debug"):
        with st.expander("🐞 Debug info"):
            st.json(msg["debug"])


# ---------- Page ----------
st.set_page_config(page_title="AI Text Assistant", page_icon="🤖")
st.title("🤖 AI Text Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = []    # chat shown on screen
if "config" not in st.session_state:
    st.session_state.config = None    # settings, filled in when Deploy is clicked
if "models" not in st.session_state:
    st.session_state.models = DEFAULT_MODELS

# ---------- Sidebar ----------
with st.sidebar:
    st.header("Settings")

    # Changes in this form do nothing until the Deploy button is clicked
    with st.form("settings"):
        api_key = st.text_input("Groq API Key", type="password", placeholder="gsk_...")
        st.caption("Get a free key at [console.groq.com/keys](https://console.groq.com/keys). "
                   "It is used only for this session and is not saved.")

        agent = st.selectbox("Select Agent", list(AGENTS.keys()))
        model = st.selectbox("Model", st.session_state.models)

        st.subheader("Answer length (words)")
        min_words = st.number_input("Min length", min_value=0, max_value=2000, value=0, step=10)
        max_words = st.number_input("Max length", min_value=10, max_value=2000, value=300, step=10)

        st.subheader("Features")
        want_summary = st.checkbox("Generate summary")
        want_chart = st.checkbox("Generate chart")
        debug = st.checkbox("Debug mode")

        deploy = st.form_submit_button("🚀 Deploy", type="primary", use_container_width=True)

    if deploy:
        if not api_key.strip():
            st.error("Please enter your Groq API key.")
        elif min_words > max_words:
            st.error("Min length cannot be greater than Max length.")
        else:
            with st.spinner("Verifying API key..."):
                ok, result = verify_api_key(api_key.strip())
            if ok:
                if result:
                    st.session_state.models = result
                if model not in st.session_state.models:
                    st.warning(f"{model} is not available for this key. Pick another model and Deploy again.")
                st.session_state.config = {
                    "api_key": api_key.strip(), "agent": agent, "model": model,
                    "min_words": int(min_words), "max_words": int(max_words),
                    "summary": want_summary, "chart": want_chart, "debug": debug,
                }
                st.success(f"✅ API key verified. Deployed. ({len(result)} models available)")
            else:
                st.session_state.config = None
                st.error(f"❌ API key check failed: {result}")

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---------- Main area ----------
config = st.session_state.config
if not config:
    st.info("👈 Enter your Groq API key, choose your settings and click **🚀 Deploy** to start.")
    st.stop()

features = [name for name, on in [("Summary", config["summary"]), ("Chart", config["chart"]),
                                  ("Debug", config["debug"])] if on]
st.caption(f"**Agent:** {config['agent']} | **Model:** {config['model']} | "
           f"**Length:** {config['min_words']}-{config['max_words']} words | "
           f"**Features:** {', '.join(features) or 'none'}")

client = Groq(api_key=config["api_key"])

# Show earlier messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "user":
            st.caption(msg["info"])
        else:
            show_extras(msg, config["debug"])

text = st.chat_input("Type your question or paste your text...")

if text and text.strip():
    info = f"Input type: {detect_input_type(text)} | Length: {len(text)} characters"
    with st.chat_message("user"):
        st.markdown(text)
        st.caption(info)

    # Build the prompt: agent instruction + length rule + last 10 messages + new text
    length_rule = f"Your answer must be at most {config['max_words']} words"
    if config["min_words"] > 0:
        length_rule += f" and at least {config['min_words']} words"
    system_prompt = f"{AGENTS[config['agent']]}\n{length_rule}."
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages[-10:]]
    messages = [{"role": "system", "content": system_prompt}] + history + [{"role": "user", "content": text}]

    with st.chat_message("assistant"):
        try:
            start = time.time()
            with st.spinner("Thinking..."):
                # extra tokens because the gpt-oss models "think" before answering
                answer, used_model, usage = call_ai(client, messages, config["model"],
                                                    max_tokens=config["max_words"] * 2 + 1000)
            st.markdown(answer)
            reply = {"role": "assistant", "content": answer}

            if config["summary"]:
                with st.spinner("Writing summary..."):
                    reply["summary"] = make_summary(client, answer, config["model"])

            if config["chart"]:
                with st.spinner("Looking for data to chart..."):
                    try:
                        reply["chart"] = make_chart_data(client, text, answer, config["model"])
                    except Exception as e:
                        reply["chart"] = None
                        reply["chart_error"] = str(e)
                if not reply["chart"]:
                    st.caption("No numeric data found to chart.")

            reply["debug"] = {
                "model_used": used_model,
                "seconds": round(time.time() - start, 2),
                "answer_words": len(answer.split()),
                "tokens": usage.model_dump() if hasattr(usage, "model_dump") else str(usage),
                "chart_error": reply.get("chart_error"),
                "messages_sent": messages,
            }
            show_extras(reply, config["debug"])
            st.caption(f"Model: {used_model}")

            st.session_state.messages += [{"role": "user", "content": text, "info": info}, reply]
        except RuntimeError as e:
            st.error(str(e))
