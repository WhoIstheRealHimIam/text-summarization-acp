from transformers import pipeline
from colorama import Fore, Style, init

init(autoreset=True)

MODEL_NAME = "google/pegasus-cnn_dailymail"


def load_model():
    print(Fore.CYAN + "Loading summarization model...")
    return pipeline(
        "summarization",
        model=MODEL_NAME,
        device=-1
    )


def summarize_text(summarizer, text, min_len, max_len):
    if len(text.split()) < 30:
        print(Fore.RED + "Text is too short.")
        return None

    try:
        result = summarizer(
            text,
            min_length=min_len,
            max_length=max_len,
            do_sample=False,
            truncation=True
        )
        return result[0]["summary_text"]

    except Exception:
        print(Fore.RED + "Failed to generate summary.")
        return None


if __name__ == "__main__":
    print(Fore.YELLOW + Style.BRIGHT + "enter your name: ")
    name = input("Name: ").strip() or "User"

    print(Fore.GREEN + f"\nWelcome {name}.")
    print(Fore.YELLOW + "Put the text u wana summarize\n")

    user_text = input("> ").strip()

    if not user_text:
        print(Fore.RED + "No text written")
        exit()

    print(Fore.YELLOW + "\nChoose summary length:")
    print("1. Short")
    print("2. Long")

    choice = input("Choose 1 or 2/ ").strip()

    if choice == "2":
        min_length = 80
        max_length = 200
        print(Fore.CYAN + "using long summary.\n")
    else:
        min_length = 50
        max_length = 140
        print(Fore.CYAN + "using short summary.\n")

    summarizer = load_model()
    summary = summarize_text(
        summarizer,
        user_text,
        min_length,
        max_length
    )

    if summary:
        print(Fore.GREEN + Style.BRIGHT + f"Summary for {name}:\n")
        print(Fore.GREEN + summary)
    else:
        print(Fore.RED + "Summary done!")
