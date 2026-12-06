from __future__ import annotations

from getpass import getpass
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
ENV_FILE = ROOT / ".env"
EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")


def main() -> None:
    if not ENV_FILE.exists():
        raise SystemExit("The project .env file is missing. Copy .env.example to .env first.")

    sender = input("Gmail address that will send verification codes: ").strip().lower()
    if not EMAIL_RE.fullmatch(sender):
        raise SystemExit("Enter a valid Gmail address.")
    app_password = getpass("Google App Password (input is hidden): ").replace(" ", "")
    if not app_password:
        raise SystemExit("The App Password cannot be blank.")

    values = {
        "SMTP_HOST": "smtp.gmail.com",
        "SMTP_PORT": "587",
        "SMTP_USERNAME": sender,
        "SMTP_PASSWORD": app_password,
        "SMTP_FROM": f"Verdant <{sender}>",
        "SMTP_STARTTLS": "true",
        "SMTP_SSL": "false",
    }

    original = ENV_FILE.read_text(encoding="utf-8").splitlines()
    output: list[str] = []
    written: set[str] = set()
    for line in original:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in line:
            key = line.split("=", 1)[0].strip()
            if key in values:
                if key not in written:
                    output.append(f"{key}={values[key]}")
                    written.add(key)
                continue
        output.append(line)
    for key, value in values.items():
        if key not in written:
            output.append(f"{key}={value}")

    ENV_FILE.write_text("\n".join(output).rstrip() + "\n", encoding="utf-8")
    print("Gmail SMTP settings saved to the project .env file. Credentials were not displayed.")
    print("Restart the API from the project root to load them.")


if __name__ == "__main__":
    main()
