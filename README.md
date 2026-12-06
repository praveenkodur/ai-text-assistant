# AI Text Assistant (Streamlit + Groq)

A simple chat app built with Streamlit and Groq.

## How to use

1. In the sidebar, enter your Groq API key (free at https://console.groq.com/keys).
2. Choose an **Agent** (General Assistant, Summarizer, Grammar Fixer, Writer, Data Analyst, Code Helper) and a **Model**.
3. Set **Min length** and **Max length** of the answer, in words.
4. Turn on any features: **Generate summary**, **Generate chart**, **Debug mode**.
5. Click **🚀 Deploy**. The app checks your API key with Groq and only then turns on your settings.
   Change any setting later and click Deploy again to apply it.

## Files

| File | Purpose |
|---|---|
| `app.py` | The Streamlit app |
| `requirements.txt` | Packages Streamlit Cloud installs |
| `.gitignore` | Files Git should ignore |

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy

1. Push to GitHub:
   ```bash
   git init
   git add .
   git commit -m "AI Text Assistant"
   git branch -M main
   git remote add origin https://github.com/<your-username>/ai-text-assistant.git
   git push -u origin main
   ```
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **Create app** → **Deploy a public app from GitHub**.
4. Choose your repository, branch `main`, and main file `app.py`.
5. Click **Deploy**. Every new `git push` updates the app automatically.
