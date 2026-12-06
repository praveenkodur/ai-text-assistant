# Simple AI Text Assistant using Groq
# Setup:  pip install groq python-dotenv
#         put GROQ_API_KEY=your_key in a .env file

import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
API_KEY = os.getenv("GROQ_API_KEY")
if not API_KEY:
    raise ValueError("GROQ_API_KEY not found. Please set it in your .env file.")

client = Groq(api_key=API_KEY)

# Models to try, in order. If one fails, the next one is used.
MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.6-27b",
]

# One instruction for each task
TASKS = {
    "1": ("Ask a Question", "Answer the user's question clearly and accurately."),
    "2": ("Summarize Text", "Summarize the user's text in a few short bullet points."),
    "3": ("Generate a Response", "Reply to the user's text in a helpful, natural way."),
    "4": ("Correct Grammar", "Correct the grammar and spelling. Show the corrected text, then list the changes."),
}


def ask_ai(text, system_prompt, history):
    """Send text to the AI and return its answer. Tries each model until one works."""
    messages = [{"role": "system", "content": system_prompt}] + history + [
        {"role": "user", "content": text}
    ]
    for model in MODELS:
        try:
            response = client.chat.completions.create(
                model=model, messages=messages, max_tokens=1500
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"(Model {model} failed: {e})")
    return "Sorry, all models failed. Please try again later."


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


def read_text():
    """Read one line, or many lines until an empty line."""
    print("Enter your text (press Enter on an empty line to finish):")
    lines = []
    while True:
        line = input()
        if line == "":
            break
        lines.append(line)
    return "\n".join(lines)


def main():
    history = []  # remembers the conversation

    while True:
        print("\n===== AI Text Assistant =====")
        for key, (name, _) in TASKS.items():
            print(f"{key}. {name}")
        print("5. Exit")

        choice = input("Choose an option (1-5): ").strip()
        if choice == "5":
            print("Goodbye!")
            break
        if choice not in TASKS:
            print("Invalid choice. Please enter 1 to 5.")
            continue

        text = read_text()
        if text.strip() == "":
            print("You entered empty text.")
            continue

        print(f"\nInput type: {detect_input_type(text)} | Length: {len(text)} characters")

        task_name, system_prompt = TASKS[choice]
        answer = ask_ai(text, system_prompt, history)
        print(f"\n--- {task_name} ---\n{answer}")

        # Save this exchange; keep only the last 10 messages
        history += [{"role": "user", "content": text}, {"role": "assistant", "content": answer}]
        history = history[-10:]


if __name__ == "__main__":
    main()
