# Verdant frontend

## Run locally

Open two PowerShell terminals from the project root:

```powershell
.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

```powershell
cd frontend
npm run dev -- --host 127.0.0.1
```

Open <http://127.0.0.1:5173/>. Keep both processes running.

## Accounts and project owner

Create an account with a name, email, and password of at least 10 characters. Email confirmation requires a configured sender; sign-up will report that delivery is unavailable until mail settings are added. Account records and feedback are stored in `instance/verdant.sqlite3`; scan history is kept in the signed-in browser.

The first verified account on a local install can view the registered user list from the profile panel. To choose a different owner, copy `.env.example` to `.env`, set `VERDANT_ADMIN_EMAIL`, then restart the API.

To send confirmation codes by email, create the private settings file and fill it with your mail provider’s details:

For Gmail, from the project root run .venv\Scripts\python.exe configure_gmail_smtp.py. It prompts for the sending address and App Password, hides the password while typing, and writes it only to the ignored .env file. Restart the API afterward.

```powershell
Copy-Item .env.example .env
```

Set `SMTP_HOST`, `SMTP_PORT`, `SMTP_FROM`, and the credentials required by that provider, then restart the API. Keep `.env` private. Until these are configured, sign-up reports that email verification is unavailable; no code is shown or written to the API log. After a successful send, codes expire after 10 minutes; the verification screen can resend a code after a 60-second cooldown.

## Included actions

- Overview, new scan, and scan history navigation
- Searchable crop guide with conditions taken from the active checkpoint
- Help panel and feedback submission tied to the signed-in account
- Account profile, sign-out, and owner-only registered user list
- ResNet-50 image analysis through the local FastAPI service
