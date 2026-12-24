# AIMv2-based-Plant-Disease-Prediction-Model
Plant disease classification on PlantVillage (38 classes) using a frozen AIMv2-Large vision encoder (CVPR 2025) with a trained linear head — 98.69% test accuracy, 0.9839 Macro-F1, benchmarked against ResNet-50 baselines. Built with PyTorch.

<div align="center">

<img src="frontend/src/assets/hero.png" alt="Verdant plant health interface" width="760" />

# 🌱 VERDANT

### FIELD INTELLIGENCE FOR EVERY LEAF

**A clearer view of plant health, one leaf at a time.**

An image-based plant disease recognition project combining a 38-class ResNet-50 model with an immersive field journal and plant guide.

[Live demo](https://verdant-plant-disease.onrender.com) · [Explore the project](#-project-at-a-glance) · [Run locally](#-run-locally) · [Model results](#-model-and-validation) · [Deployment](#-deployment-status)

<br />

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/Frontend-React-61DAFB?logo=react&logoColor=black)
![TypeScript](https://img.shields.io/badge/Language-TypeScript-3178C6?logo=typescript&logoColor=white)
![PyTorch](https://img.shields.io/badge/Model-PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Classes](https://img.shields.io/badge/Conditions-38-52734F)

</div>

---

## 🌿 Project at a glance

Verdant helps users explore plant leaf images and review likely conditions. A user uploads a leaf image, the API preprocesses it, and a fine-tuned ResNet-50 returns its leading predictions. The interface connects each scan with a field guide and a personal journal.

| Capture | Understand | Remember |
|---|---|---|
| Upload a leaf photo | Review the leading model predictions | Keep recent scans in the browser journal |
| Supported: JPEG, PNG, WebP | Explore 38 crop-condition classes | Browse crop and condition guidance |

> **Privacy note:** Images are sent to the API for inference. The prediction endpoint processes the image in memory and does not write the uploaded image to disk.

## ✨ Highlights

- **38-class recognition** across supported crops and conditions.
- **ImageNet-pretrained ResNet-50**, fine-tuned on the final residual stage and classification head.
- **Validation-based checkpoint selection** using macro F1 and early stopping.
- **Email OTP account verification** when SMTP is configured.
- **Field guide, feedback, and account features** in a responsive React interface.
- **Local development with SQLite** and hosted database support through PostgreSQL.
- **Single-origin deployment setup**: the production container builds the frontend and serves it through FastAPI.

## 🧭 How it works

```mermaid
flowchart LR
    Person[User] --> Browser[Verdant web interface]
    Browser -->|Image and API requests| API[FastAPI service]
    API --> Model[ResNet-50 predictor]
    API --> DB[(SQLite locally<br/>PostgreSQL when hosted)]
    API --> SMTP[SMTP server<br/>email verification]
    Model --> API
    API --> Browser
```

For local development, Vite serves the frontend and proxies `/api` requests to FastAPI. In the production Docker image, Vite builds the frontend and FastAPI serves the built files from the same origin.

## 🧠 Model and validation

The application uses the fine-tuned ResNet-50 checkpoint:

```text
dataset/PlantVillage/results/resnet50_layer4_finetune/resnet50_layer4_best.pt
```

| Item | Value |
|---|---:|
| Classes | 38 |
| Training images | 35,726 |
| Validation images | 7,870 |
| Validation accuracy | **98.32%** |
| Validation macro F1 | **97.27%** |
| Best checkpoint | Epoch 15 |
| Selection criterion | Validation macro F1 |

The checkpoint was selected using the validation split. **No official test-set performance is reported here.** The model’s softmax scores are not probability-calibrated; treat them as model scores, not certainty.

The training and inference preprocessing resizes images to 256 pixels, center-crops to 224 × 224, and applies ImageNet normalization.

## 🖥️ Run locally

### Requirements

- Python 3.12
- Node.js compatible with the project’s Vite version
- Git
- SMTP credentials if you want to test account verification by email

### 1. Clone the repository

```powershell
git clone https://github.com/rajpriyanshu148/AIMv2-based-Plant-Disease-Prediction-Model.git
cd AIMv2-based-Plant-Disease-Prediction-Model
```

### 2. Set up the API

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-api.txt
Copy-Item .env.example .env
```

The API requirements install CPU PyTorch for inference. If you plan to train on an NVIDIA GPU, install a CUDA-enabled PyTorch build in a separate training environment.

### 3. Configure local environment

Edit `.env` in the project root. It is ignored by Git.

```dotenv
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_USERNAME=your-address@gmail.com
SMTP_PASSWORD=your-google-app-password
SMTP_FROM=Verdant <your-address@gmail.com>
SMTP_STARTTLS=true
SMTP_SSL=false

VERDANT_COOKIE_SECURE=false
VERDANT_CODE_SECRET=replace-with-a-long-random-secret
VERDANT_ADMIN_EMAIL=your-owner-email@example.com

# Leave blank for local SQLite.
DATABASE_URL=
```

For Gmail, use a Google App Password rather than your normal account password. Generate a long verification-code secret locally with:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Never put real SMTP credentials, database passwords, or generated secrets in the README or GitHub.

### 4. Start the API

In one PowerShell window, from the project root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

### 5. Start the frontend

In a second PowerShell window:

```powershell
cd frontend
npm ci
npm run dev -- --host 127.0.0.1
```

Open [http://127.0.0.1:5173](http://127.0.0.1:5173).

The API health check is available at [http://127.0.0.1:8000/api/health](http://127.0.0.1:8000/api/health), and interactive API documentation is at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

Without SMTP settings, account registration returns an email-verification-unavailable message.

## 🔌 API overview

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | Service and model health check |
| `GET /api/auth/me` | Current sign-in status |
| `POST /api/auth/register` | Start account registration and send an OTP |
| `POST /api/auth/verify` | Verify an emailed OTP |
| `POST /api/auth/login` | Sign in |
| `POST /api/auth/logout` | Sign out |
| `POST /api/auth/resend` | Resend a verification code |
| `GET /api/classes` | List supported classes |
| `POST /api/predict` | Analyze an uploaded image |
| `POST /api/feedback` | Submit signed-in user feedback |
| `GET /api/admin/users` | List users for the configured owner |

## ☁️ Deployment status

**Live on Render:** [https://verdant-plant-disease.onrender.com](https://verdant-plant-disease.onrender.com) (health check: [`/api/health`](https://verdant-plant-disease.onrender.com/api/health))

The repository includes both a production [`Dockerfile`](Dockerfile) (building the React frontend and serving it from FastAPI on the same origin) and a Render Blueprint ([`render.yaml`](render.yaml)). Auto-deploy is enabled on pushes to `main`.

### Deploy on Render

1. In Render, choose **New → Blueprint** (or **New → Web Service → Docker**) and connect this GitHub repository.
2. Render detects `render.yaml`, builds the Docker image on the `free` plan, checks `GET /api/health`, and generates `VERDANT_CODE_SECRET` with `VERDANT_COOKIE_SECURE=true`.
3. In the Render **Environment** tab, add any private/optional variables:
   - `DATABASE_URL` — PostgreSQL connection string (e.g., Supabase Session pooler or Render Postgres with SSL). Without it, SQLite storage is ephemeral across restarts/redeploys.
   - `SMTP_HOST`, `SMTP_USERNAME`, `SMTP_PASSWORD`, `SMTP_FROM` — required to enable email OTP account registration.
   - `VERDANT_ADMIN_EMAIL` — optional owner email for `GET /api/admin/users`.

> **Memory note:** Render's Free web service has 512 MB RAM and spins down after inactivity. Running CPU PyTorch with the ResNet-50 checkpoint is tight on 512 MB; upgrade to a larger instance if you observe out-of-memory restarts under load.

### Google Cloud Run alternative

You can also deploy the same `Dockerfile` to Google Cloud Run with Supabase PostgreSQL by setting `DATABASE_URL`, SMTP secrets, `VERDANT_CODE_SECRET`, `VERDANT_COOKIE_SECURE=true`, and `VERDANT_ADMIN_EMAIL` as service environment variables/secrets. Review the current [Cloud Run pricing and free quota](https://cloud.google.com/run/pricing), [Google Cloud Free Tier terms](https://docs.cloud.google.com/free/docs/free-cloud-features), and [Supabase pause policy](https://supabase.com/docs/guides/platform/free-project-pausing).

## 📁 Project documents

- [Email OTP setup guide](deliverables/verdant_email_otp_setup_guide.docx)
- [Project report (PDF)](deliverables/verdant_project_report.pdf)
- [Project report (Word)](deliverables/verdant_project_report.docx)
- [Project presentation](deliverables/verdant_project_presentation.pptx)

## 🎓 Academic project

**Student:** Priyanshu Sisodiya  
**Institution:** ITMO University  
**Program:** Semester Exchange Student  
**Course:** Advanced Machine Learning / Specialised Technology of Machine Learning  
**Session:** 2026–2027  
**Professor:** Gladilin Petr Evgenyevich

---

<div align="center">

**VERDANT · FIELD INTELLIGENCE**  
*Grow with good instincts.*

</div>
