"""HTTP bridge between the React client and the local ResNet-50 predictor."""

from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
import time

import logging
import os
import re
import smtplib

_env_path = Path(__file__).resolve().with_name(".env")
if _env_path.is_file():
    for _line in _env_path.read_text(encoding="utf-8").splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _key, _value = _line.split("=", 1)
            os.environ.setdefault(_key.strip(), _value.strip().strip("'\"").split(" #", 1)[0])

from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from pydantic import BaseModel, Field
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles

from src.resnet50_predictor import ResNet50Predictor
from src import auth_store


MAX_IMAGE_BYTES = 12 * 1024 * 1024
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
logger = logging.getLogger("verdant.auth")


@asynccontextmanager
async def lifespan(app: FastAPI):
    auth_store.initialize_auth_db()
    app.state.predictor = ResNet50Predictor()
    yield


app = FastAPI(
    title="Plant Health API",
    version="1.0.0",
    lifespan=lifespan,
)


class RegistrationInput(BaseModel):
    name: str = Field(min_length=2, max_length=80)
    email: str = Field(min_length=5, max_length=254)
    password: str = Field(min_length=10, max_length=128)


class VerificationInput(BaseModel):
    email: str = Field(min_length=5, max_length=254)
    code: str = Field(min_length=6, max_length=6)


class ResendVerificationInput(BaseModel):
    email: str = Field(min_length=5, max_length=254)


class LoginInput(BaseModel):
    email: str = Field(min_length=5, max_length=254)
    password: str = Field(min_length=1, max_length=128)


class FeedbackInput(BaseModel):
    category: str = Field(min_length=2, max_length=32)
    message: str = Field(min_length=10, max_length=2000)


def _public_user(user: dict) -> dict:
    public = {key: user[key] for key in ("id", "name", "email", "verified_at", "created_at")}
    admin_email = os.getenv("VERDANT_ADMIN_EMAIL", "").strip().lower()
    # On a local install, the first verified account becomes the project owner.
    # A configured admin email overrides that bootstrap rule.
    public["is_admin"] = (
        user["email"].lower() == admin_email if admin_email else user["id"] == 1
    )
    return public


def _set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        auth_store.SESSION_COOKIE,
        token,
        max_age=auth_store.SESSION_DAYS * 24 * 60 * 60,
        httponly=True,
        secure=os.getenv("VERDANT_COOKIE_SECURE", "false").lower() == "true",
        samesite="lax",
        path="/",
    )


def _require_user(request: Request) -> dict:
    user = auth_store.get_user_for_session(request.cookies.get(auth_store.SESSION_COOKIE))
    if not user:
        raise HTTPException(status_code=401, detail="Sign in to continue.")
    return user


@app.get("/api/auth/me")
def auth_me(request: Request):
    user = auth_store.get_user_for_session(request.cookies.get(auth_store.SESSION_COOKIE))
    return {"authenticated": bool(user), "user": _public_user(user) if user else None}


@app.post("/api/auth/register")
def auth_register(payload: RegistrationInput):
    email = payload.email.strip().lower()
    if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", email):
        raise HTTPException(status_code=422, detail="Enter a valid email address.")
    if not os.getenv("SMTP_HOST") or not (os.getenv("SMTP_FROM") or os.getenv("SMTP_USERNAME")):
        raise HTTPException(
            status_code=503,
            detail="Email verification is not set up for this project yet. The project owner must configure an email sender and restart the API before accounts can be created.",
        )
    try:
        normalized_email, code = auth_store.start_registration(payload.name, email, payload.password)
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    try:
        auth_store._deliver_verification_code(normalized_email, payload.name.strip(), code)
    except auth_store.EmailDeliveryNotConfigured as error:
        raise HTTPException(status_code=503, detail="Email verification is unavailable right now. Please try again later.") from error
    except (OSError, ValueError, smtplib.SMTPException) as error:
        logger.exception("Email verification could not be delivered")
        raise HTTPException(status_code=503, detail="We could not send a verification email. Please try again later.") from error
    return {"message": "We sent a verification code to your email. It expires in 10 minutes.", "email": normalized_email}


@app.post("/api/auth/resend")
def auth_resend(payload: ResendVerificationInput):
    email = payload.email.strip().lower()
    if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", email):
        raise HTTPException(status_code=422, detail="Enter a valid email address.")
    if not os.getenv("SMTP_HOST") or not (os.getenv("SMTP_FROM") or os.getenv("SMTP_USERNAME")):
        raise HTTPException(
            status_code=503,
            detail="Email verification is not set up for this project yet. The project owner must configure an email sender and restart the API before accounts can be created.",
        )
    try:
        name, code = auth_store.resend_registration(email)
    except ValueError as error:
        detail = str(error)
        status = 429 if detail.startswith("Wait ") else 400
        raise HTTPException(status_code=status, detail=detail) from error
    try:
        auth_store._deliver_verification_code(email, name, code)
    except (OSError, ValueError, smtplib.SMTPException) as error:
        logger.exception("Email verification could not be resent")
        raise HTTPException(status_code=503, detail="We could not send a verification email. Please try again later.") from error
    return {"message": "A new verification code was sent. It expires in 10 minutes."}


@app.post("/api/auth/verify")
def auth_verify(payload: VerificationInput, response: Response):
    try:
        user, token = auth_store.verify_registration(payload.email, payload.code)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    _set_session_cookie(response, token)
    return {"authenticated": True, "user": _public_user(user)}


@app.post("/api/auth/login")
def auth_login(payload: LoginInput, response: Response):
    try:
        user, token = auth_store.authenticate(payload.email, payload.password)
    except ValueError as error:
        raise HTTPException(status_code=401, detail=str(error)) from error
    _set_session_cookie(response, token)
    return {"authenticated": True, "user": _public_user(user)}


@app.post("/api/auth/logout")
def auth_logout(request: Request, response: Response):
    auth_store.delete_session(request.cookies.get(auth_store.SESSION_COOKIE))
    response.delete_cookie(auth_store.SESSION_COOKIE, path="/")
    return {"authenticated": False}


@app.get("/api/health")
def health():
    return {
        "status": "ready",
        "model": "ResNet-50 layer4 fine-tune",
        "classes": 38,
    }


@app.get("/api/classes")
def class_list(request: Request):
    _require_user(request)
    return {
        "classes": [
            {
                "class_name": class_name,
                "display_label": class_name.replace("___", " · ").replace("_", " "),
                "crop": class_name.split("___", 1)[0].replace("_", " "),
            }
            for class_name in app.state.predictor.classes
        ]
    }


@app.post("/api/feedback")
def submit_feedback(payload: FeedbackInput, request: Request):
    user = _require_user(request)
    auth_store.save_feedback(user["id"], payload.category, payload.message)
    return {"saved": True, "message": "Thanks — your feedback was saved for the project owner."}


@app.get("/api/admin/users")
def admin_users(request: Request):
    user = _require_user(request)
    admin_email = os.getenv("VERDANT_ADMIN_EMAIL", "").strip().lower()
    is_admin = user["email"].lower() == admin_email if admin_email else user["id"] == 1
    if not is_admin:
        raise HTTPException(status_code=403, detail="This account is not configured as the project owner.")
    return {"users": auth_store.list_users()}


@app.post("/api/predict")
async def predict(request: Request, file: UploadFile = File(...)):
    # The app is account-gated so scan activity is tied to a verified user.
    # The local model itself still stores no uploaded image.
    _require_user(request)
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Upload a JPEG, PNG, or WebP image.")

    content = await file.read(MAX_IMAGE_BYTES + 1)
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")
    if len(content) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image must be 12 MB or smaller.")

    try:
        with Image.open(BytesIO(content)) as candidate:
            if candidate.format not in ALLOWED_FORMATS:
                raise HTTPException(status_code=415, detail="Upload a JPEG, PNG, or WebP image.")
            candidate.verify()
        with Image.open(BytesIO(content)) as source:
            image = source.convert("RGB")
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(status_code=400, detail="The file could not be read as an image.") from None

    started = time.perf_counter()
    try:
        result = await run_in_threadpool(app.state.predictor.predict, image, 3)
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail="The prediction model is unavailable.") from error

    return {
        **result,
        "filename": Path(file.filename or "leaf-image").name,
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
    }


# In production, serve the compiled React app from this same origin so API calls
# and secure session cookies do not require cross-origin configuration.
frontend_dist = Path(__file__).resolve().parent / "frontend" / "dist"
if frontend_dist.is_dir():
    app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")
