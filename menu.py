"""AIROST ASL - main menu.

Run:
    python .\\menu.py

Pick what you want to test. The menu shows the command to run, and can
start it for you.
"""

from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent

OPTIONS = {
    "1": {
        "name": "Alphabet A-Z (still letters + J/Z motion)",
        "script": "live_combined.py",
        "tips": [
            "Show a still letter and it is read automatically.",
            "For J or Z: press R, make the motion, press SPACE.",
            "Press Q to quit.",
        ],
    },
    "2": {
        "name": "Build words from letters (with J/Z)",
        "script": "live_words_jz.py",
        "tips": [
            "Hold each letter for about 1 second to add it.",
            "For J or Z: press R, make the motion, press R again.",
            "SPACE adds a space, BACKSPACE deletes, C clears, Q quits.",
        ],
    },
    "3": {
        "name": "Whole-word recognizer (CAT, DOG, BOOK)",
        "script": "live_word_test.py",
        "tips": [
            "Press R, spell the whole word letter by letter,",
            "wait about a second, then press SPACE.",
            "Press Q to quit.",
        ],
    },
    "4": {
        "name": "Digits 0-10",
        "script": "live_gesture.py",
        "tips": [
            "Press R to record, make the digit , press SPACE.",
            "Press Q to quit.",
        ],
    },
}

LINE = "=" * 58


def show_menu():
    print()
    print(LINE)
    print("   Welcome to the AIROST ASL Recognition System")
    print(LINE)
    print("Which feature do you want to test?")
    print()
    for key, option in OPTIONS.items():
        print(f"  {key}. {option['name']}")
    print("  0. Exit")
    print()


def run_option(option):
    script = ROOT / option["script"]
    command = f"python .\\{option['script']}"

    print()
    print(LINE)
    print(f"You chose: {option['name']}")
    print(LINE)
    print("Please type this command in the terminal:")
    print()
    print(f"    {command}")
    print()
    print("How to use it:")
    for tip in option["tips"]:
        print(f"  - {tip}")
    print()

    if not script.exists():
        print(f"Note: {option['script']} was not found in this folder.")
        return

    answer = input("Run it now from this menu? (y/n): ").strip().lower()
    if answer in ("y", "yes"):
        print(f"\nStarting {option['script']} ...\n")
        subprocess.run([sys.executable, str(script)], cwd=ROOT)
        print("\nProgram closed. Back to the menu.")


def main():
    while True:
        show_menu()
        choice = input("Enter 1, 2, 3, 4 (or 0 to exit): ").strip()

        if choice in ("0", "q", "Q"):
            print("\nGoodbye!")
            break
        if choice in OPTIONS:
            run_option(OPTIONS[choice])
        else:
            print("\nPlease enter 1, 2, 3, 4 or 0.")


if __name__ == "__main__":
    main()
