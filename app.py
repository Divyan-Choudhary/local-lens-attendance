"""Local Lens Facial Recognition & Attendance System backend with Anti-Spoofing & Admin Security."""
from __future__ import annotations

import base64
import calendar
import csv
import hashlib
import hmac
import io
import json
import os
import secrets
import sqlite3
import time
import uuid
from contextlib import asynccontextmanager, contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Iterator

import face_recognition
import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("LOCAL_LENS_ATTENDANCE_DATA", BASE_DIR / "data"))
FACES_DIR = DATA_DIR / "faces"
DB_PATH = DATA_DIR / "attendance.db"
STATIC_DIR = BASE_DIR / "static"

FACE_MATCH_TOLERANCE = 0.54
ADMIN_FACE_TOLERANCE = 0.46
DUPLICATE_ENROLL_TOLERANCE = 0.42
FEATURE_MAP_TOLERANCE = 0.38
MIN_LIVENESS_FRAMES = 5
MAX_LIVENESS_FRAMES = 12
SAME_FACE_FRAME_TOLERANCE = 0.45
CHALLENGE_TTL_SECONDS = 120

ADMIN_COOKIE_NAME = "locallens_admin_session"
SESSION_TTL_SECONDS = 8 * 3600
MAX_LOGIN_ATTEMPTS = 5
LOCKOUT_SECONDS = 60

_ACTIVE_CHALLENGES: dict[str, tuple[str, float]] = {}
_LOGIN_FAILURES: dict[str, tuple[int, float]] = {}


def ensure_storage() -> None:
    """Create data directories and initialize/migrate SQLite schema."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FACES_DIR.mkdir(parents=True, exist_ok=True)
    with get_db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS people (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                identifier TEXT NOT NULL DEFAULT '',
                encoding TEXT NOT NULL,
                feature_map TEXT NOT NULL DEFAULT '{}',
                photo_filename TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS face_templates (
                id TEXT PRIMARY KEY,
                person_id TEXT NOT NULL,
                encoding TEXT NOT NULL,
                feature_map TEXT NOT NULL DEFAULT '{}',
                label TEXT NOT NULL DEFAULT 'primary',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS attendance (
                id TEXT PRIMARY KEY,
                person_id TEXT NOT NULL,
                person_name TEXT NOT NULL,
                identifier TEXT NOT NULL DEFAULT '',
                date TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Present',
                confidence REAL NOT NULL,
                feature_similarity REAL NOT NULL DEFAULT 0.0,
                liveness_score REAL NOT NULL DEFAULT 0.0,
                UNIQUE(person_id, date)
            )
            """
        )
        # Safe migrations for existing databases
        people_cols = {r[1] for r in conn.execute("PRAGMA table_info(people)").fetchall()}
        if "feature_map" not in people_cols:
            conn.execute("ALTER TABLE people ADD COLUMN feature_map TEXT NOT NULL DEFAULT '{}'")

        att_cols = {r[1] for r in conn.execute("PRAGMA table_info(attendance)").fetchall()}
        if "liveness_score" not in att_cols:
            conn.execute("ALTER TABLE attendance ADD COLUMN liveness_score REAL NOT NULL DEFAULT 0.0")
        if "feature_similarity" not in att_cols:
            conn.execute("ALTER TABLE attendance ADD COLUMN feature_similarity REAL NOT NULL DEFAULT 0.0")

        conn.execute("CREATE INDEX IF NOT EXISTS idx_attendance_date ON attendance(date)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_attendance_person ON attendance(person_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_templates_person ON face_templates(person_id)")

        # Ensure a persistent session secret exists
        sec_row = conn.execute("SELECT value FROM settings WHERE key = 'session_secret'").fetchone()
        if not sec_row:
            conn.execute(
                "INSERT INTO settings (key, value) VALUES ('session_secret', ?)",
                (secrets.token_hex(32),),
            )
        conn.execute("PRAGMA journal_mode=WAL")
        conn.commit()


@contextmanager
def get_db() -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with row factory and busy timeout enabled."""
    conn = sqlite3.connect(DB_PATH, timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


# --- Admin Auth Helpers ---

def _hash_password(password: str, salt_hex: str) -> str:
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), 200_000)
    return dk.hex()


def _get_setting(conn: sqlite3.Connection, key: str) -> str | None:
    row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else None


def _is_admin_configured(conn: sqlite3.Connection) -> bool:
    return _get_setting(conn, "admin_hash") is not None


def _sign_session_token(secret_hex: str, expires_at: int) -> str:
    payload = f"admin:{expires_at}"
    sig = hmac.new(bytes.fromhex(secret_hex), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{payload}:{sig}"


def _verify_session_token(token: str | None, secret_hex: str) -> bool:
    if not token:
        return False
    parts = token.split(":")
    if len(parts) != 3 or parts[0] != "admin":
        return False
    try:
        expires_at = int(parts[1])
    except ValueError:
        return False
    if expires_at < int(time.time()):
        return False
    expected_sig = hmac.new(
        bytes.fromhex(secret_hex), f"admin:{expires_at}".encode("utf-8"), hashlib.sha256
    ).hexdigest()
    return hmac.compare_digest(parts[2], expected_sig)


def _set_admin_cookie(response: Response, secret_hex: str) -> None:
    expires_at = int(time.time()) + SESSION_TTL_SECONDS
    token = _sign_session_token(secret_hex, expires_at)
    response.set_cookie(
        key=ADMIN_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="strict",
        max_age=SESSION_TTL_SECONDS,
        path="/",
    )


def require_admin(request: Request) -> None:
    """FastAPI dependency enforcing authenticated Admin session."""
    ensure_storage()
    with get_db() as conn:
        if not _is_admin_configured(conn):
            raise HTTPException(
                status_code=401,
                detail="Admin password not set. Set up Admin access first.",
            )
        secret_hex = _get_setting(conn, "session_secret") or ""
    token = request.cookies.get(ADMIN_COOKIE_NAME)
    if not _verify_session_token(token, secret_hex):
        raise HTTPException(status_code=401, detail="Admin authentication required.")


# --- Image & Facial Feature Helpers ---

def decode_image_bytes(raw_bytes: bytes) -> np.ndarray:
    """Decode image bytes into an RGB numpy array with EXIF orientation applied."""
    try:
        img = Image.open(io.BytesIO(raw_bytes))
        img = ImageOps.exif_transpose(img).convert("RGB")
        return np.array(img)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc


def decode_base64_image(image_base64: str) -> tuple[bytes, np.ndarray]:
    """Decode a base64 image string or data URL into raw bytes and RGB array."""
    payload = image_base64.split(",", 1)[-1]
    try:
        raw = base64.b64decode(payload)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid base64 image payload.") from exc
    if not raw:
        raise HTTPException(status_code=400, detail="Empty image payload.")
    return raw, decode_image_bytes(raw)


async def read_image_payload(
    file: UploadFile | None, image_base64: str | None
) -> tuple[bytes, np.ndarray]:
    """Read image from either multipart file upload or base64 data URL."""
    if file is not None:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Empty image payload.")
        return raw, decode_image_bytes(raw)
    if image_base64:
        return decode_base64_image(image_base64)
    raise HTTPException(status_code=400, detail="Provide an image file or webcam capture.")


def save_face_thumbnail(raw_bytes: bytes, location: tuple[int, int, int, int], person_id: str) -> str:
    """Crop a padded face thumbnail and save as JPEG."""
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_bytes))).convert("RGB")
    top, right, bottom, left = location
    h, w = img.height, img.width
    pad_y = max(20, int((bottom - top) * 0.3))
    pad_x = max(20, int((right - left) * 0.3))
    crop_box = (
        max(0, left - pad_x),
        max(0, top - pad_y),
        min(w, right + pad_x),
        min(h, bottom + pad_y),
    )
    thumb = img.crop(crop_box).resize((256, 256), Image.Resampling.LANCZOS)
    filename = f"{person_id}.jpg"
    thumb.save(FACES_DIR / filename, format="JPEG", quality=90)
    return filename


def _dist(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    return float(np.linalg.norm(np.array(p1, dtype=np.float64) - np.array(p2, dtype=np.float64)))


def _eye_aspect_ratio(eye_pts: list[tuple[int, int]]) -> float:
    """Compute Eye Aspect Ratio (EAR) from 6 eye landmark points."""
    if len(eye_pts) < 6:
        return 0.3
    v1 = _dist(eye_pts[1], eye_pts[5])
    v2 = _dist(eye_pts[2], eye_pts[4])
    h = _dist(eye_pts[0], eye_pts[3])
    if h < 1e-6:
        return 0.3
    return (v1 + v2) / (2.0 * h)


def extract_facial_feature_map(
    rgb_image: np.ndarray, location: tuple[int, int, int, int]
) -> dict[str, float]:
    """
    Extract hair- and beard-invariant 68-point facial landmark geometry ratios.

    Focuses on upper and mid-face landmarks (eyes, eyebrows, nose, upper mouth)
    so haircuts and shaving/growing facial hair do not break matching.
    """
    landmarks_list = face_recognition.face_landmarks(rgb_image, face_locations=[location])
    if not landmarks_list:
        return {}

    lm = landmarks_list[0]
    left_eye = lm.get("left_eye", [])
    right_eye = lm.get("right_eye", [])
    nose_tip = lm.get("nose_tip", [])
    top_lip = lm.get("top_lip", [])
    bottom_lip = lm.get("bottom_lip", [])
    left_brow = lm.get("left_eyebrow", [])
    right_brow = lm.get("right_eyebrow", [])

    if not (left_eye and right_eye and nose_tip and top_lip and bottom_lip):
        return {}

    left_eye_center = np.mean(left_eye, axis=0)
    right_eye_center = np.mean(right_eye, axis=0)
    iod = float(np.linalg.norm(right_eye_center - left_eye_center))
    if iod < 1e-6:
        return {}

    eye_mid = (left_eye_center + right_eye_center) / 2.0
    nose_center = np.mean(nose_tip, axis=0)
    mouth_pts = np.array(top_lip + bottom_lip, dtype=np.float64)
    mouth_center = np.mean(mouth_pts, axis=0)

    mouth_width = float(np.max(mouth_pts[:, 0]) - np.min(mouth_pts[:, 0]))
    brow_mid = (
        (np.mean(left_brow, axis=0) + np.mean(right_brow, axis=0)) / 2.0
        if (left_brow and right_brow)
        else eye_mid
    )

    left_ear = _eye_aspect_ratio(left_eye)
    right_ear = _eye_aspect_ratio(right_eye)

    return {
        "eye_to_nose_ratio": round(float(np.linalg.norm(nose_center - eye_mid)) / iod, 4),
        "nose_to_mouth_ratio": round(float(np.linalg.norm(mouth_center - nose_center)) / iod, 4),
        "eye_to_mouth_ratio": round(float(np.linalg.norm(mouth_center - eye_mid)) / iod, 4),
        "mouth_width_ratio": round(mouth_width / iod, 4),
        "brow_to_eye_ratio": round(float(np.linalg.norm(eye_mid - brow_mid)) / iod, 4),
        "ear_avg": round((left_ear + right_ear) / 2.0, 4),
        "yaw_offset": round(float(nose_center[0] - eye_mid[0]) / iod, 4),
    }


def compare_feature_maps(saved_map: dict[str, float], live_map: dict[str, float]) -> float:
    """Return mean absolute ratio difference across hair/beard-invariant facial geometry."""
    keys = (
        "eye_to_nose_ratio",
        "nose_to_mouth_ratio",
        "eye_to_mouth_ratio",
        "mouth_width_ratio",
        "brow_to_eye_ratio",
    )
    diffs = [abs(saved_map[k] - live_map[k]) for k in keys if k in saved_map and k in live_map]
    if not diffs:
        return 0.0
    return float(sum(diffs) / len(diffs))


def _check_frame_texture(rgb_image: np.ndarray, location: tuple[int, int, int, int]) -> float:
    """Compute edge/gradient sharpness score on the face crop to detect flat/blurry spoofs."""
    top, right, bottom, left = location
    h, w = rgb_image.shape[:2]
    crop = rgb_image[max(0, top) : min(h, bottom), max(0, left) : min(w, right)]
    if crop.size == 0:
        return 0.0
    gray = np.mean(crop.astype(np.float32), axis=2)
    gx = np.diff(gray, axis=1)
    gy = np.diff(gray, axis=0)
    return float(np.mean(np.abs(gx)) + np.mean(np.abs(gy)))


def verify_liveness(frames: list[np.ndarray]) -> tuple[bool, float, str, dict]:
    """Verify live person across multi-frame sequence (anti-photo / anti-swap)."""
    if len(frames) < MIN_LIVENESS_FRAMES:
        return (
            False,
            0.0,
            f"Liveness check requires at least {MIN_LIVENESS_FRAMES} live frames; got {len(frames)}.",
            {},
        )

    frame_diffs: list[float] = []
    for i in range(1, len(frames)):
        if frames[i].shape != frames[i - 1].shape:
            frame_diffs.append(5.0)
        else:
            diff = float(np.mean(np.abs(frames[i].astype(np.float32) - frames[i - 1].astype(np.float32))))
            frame_diffs.append(diff)

    if max(frame_diffs) < 0.8 or sum(1 for d in frame_diffs if d < 0.15) >= len(frame_diffs) - 1:
        return (
            False,
            10.0,
            "Liveness failed: static or frozen image detected. Please look at the live camera.",
            {},
        )

    ears: list[float] = []
    yaws: list[float] = []
    centers_x: list[float] = []
    texture_scores: list[float] = []
    encodings_seq: list[np.ndarray] = []
    best_frame_data: dict | None = None
    best_ear = -1.0

    for idx, frame in enumerate(frames):
        locs = face_recognition.face_locations(frame, model="hog")
        if not locs:
            return False, 15.0, f"Liveness failed: face lost in frame {idx + 1}. Keep your face centered.", {}
        if len(locs) > 1:
            return False, 15.0, "Liveness failed: multiple faces in frame. Scan one person at a time.", {}

        loc = locs[0]
        encs = face_recognition.face_encodings(frame, known_face_locations=[loc])
        if not encs:
            return False, 15.0, "Liveness failed: could not extract facial features.", {}

        fmap = extract_facial_feature_map(frame, loc)
        if not fmap:
            return False, 20.0, "Liveness failed: could not map facial landmarks.", {}

        encodings_seq.append(encs[0])
        ear = fmap["ear_avg"]
        ears.append(ear)
        yaws.append(fmap["yaw_offset"])
        top, right, bottom, left = loc
        centers_x.append(((left + right) / 2.0) / max(1, frame.shape[1]))
        texture_scores.append(_check_frame_texture(frame, loc))

        if ear > best_ear:
            best_ear = ear
            best_frame_data = {
                "encoding": encs[0],
                "location": loc,
                "feature_map": fmap,
                "frame": frame,
            }

    ref_enc = encodings_seq[0]
    for enc in encodings_seq[1:]:
        if float(face_recognition.face_distance([ref_enc], enc)[0]) > SAME_FACE_FRAME_TOLERANCE:
            return (
                False,
                20.0,
                "Liveness failed: face changed during capture. Do not swap photos or people.",
                {},
            )

    if float(np.mean(texture_scores)) < 2.0:
        return (
            False,
            25.0,
            "Liveness failed: image lacks natural facial detail (possible flat photo or poor lighting).",
            {},
        )

    min_ear = min(ears)
    max_ear = max(ears)
    ear_drop = max_ear - min_ear
    blink_detected = ear_drop >= 0.032 and min_ear <= max_ear * 0.88

    yaw_range = max(yaws) - min(yaws)
    center_shift = max(centers_x) - min(centers_x)
    motion_detected = yaw_range >= 0.030 or center_shift >= 0.018

    if not blink_detected:
        return (
            False,
            35.0,
            "Liveness failed: no natural eye blink detected. Please blink once while scanning (photos cannot blink).",
            {},
        )

    if not motion_detected and float(np.mean(frame_diffs)) < 1.5:
        return (
            False,
            45.0,
            "Liveness failed: insufficient natural head movement. Slightly turn or nod your head while blinking.",
            {},
        )

    score = min(
        99.5,
        round(65.0 + min(20.0, ear_drop * 220.0) + min(14.5, (yaw_range + center_shift) * 120.0), 1),
    )
    return True, score, "Liveness verified", best_frame_data or {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_storage()
    yield


app = FastAPI(title="Local Lens Facial Recognition & Attendance", version="1.2.0", lifespan=lifespan)
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


@app.get("/", response_class=HTMLResponse)
def index() -> FileResponse:
    """Serve the web UI."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI not found.")
    return FileResponse(index_path)


@app.get("/api/faces/{filename}")
def get_face_image(filename: str) -> FileResponse:
    """Serve an enrolled person's face thumbnail."""
    safe_name = Path(filename).name
    target = FACES_DIR / safe_name
    if not target.exists():
        raise HTTPException(status_code=404, detail="Face thumbnail not found.")
    return FileResponse(target)


# --- Admin Auth Endpoints ---

@app.get("/api/admin/status")
def admin_status(request: Request) -> dict:
    """Check whether Admin password & Admin face are configured and session is authenticated."""
    ensure_storage()
    with get_db() as conn:
        configured = _is_admin_configured(conn)
        face_configured = _get_setting(conn, "admin_encoding") is not None
        secret_hex = _get_setting(conn, "session_secret") or ""
    authenticated = configured and _verify_session_token(request.cookies.get(ADMIN_COOKIE_NAME), secret_hex)
    return {
        "configured": configured,
        "authenticated": authenticated,
        "face_configured": face_configured,
    }


@app.post("/api/admin/setup")
def admin_setup(response: Response, password: str = Form(...)) -> dict:
    """One-time setup of the Admin password."""
    ensure_storage()
    clean_pw = password.strip()
    if len(clean_pw) < 6:
        raise HTTPException(status_code=400, detail="Admin password must be at least 6 characters.")
    with get_db() as conn:
        if _is_admin_configured(conn):
            raise HTTPException(status_code=409, detail="Admin password is already configured.")
        salt_hex = secrets.token_hex(16)
        pw_hash = _hash_password(clean_pw, salt_hex)
        conn.execute("INSERT INTO settings (key, value) VALUES ('admin_salt', ?)", (salt_hex,))
        conn.execute("INSERT INTO settings (key, value) VALUES ('admin_hash', ?)", (pw_hash,))
        conn.commit()
        secret_hex = _get_setting(conn, "session_secret") or ""
    _set_admin_cookie(response, secret_hex)
    return {"configured": True, "authenticated": True}


@app.post("/api/admin/login")
def admin_login(request: Request, response: Response, password: str = Form(...)) -> dict:
    """Authenticate as Admin with brute-force lockout protection."""
    ensure_storage()
    client_ip = request.client.host if request.client else "local"
    now = time.time()
    expired_failures = [ip for ip, (_, until) in _LOGIN_FAILURES.items() if until and until < now]
    for ip in expired_failures:
        _LOGIN_FAILURES.pop(ip, None)
    fails, locked_until = _LOGIN_FAILURES.get(client_ip, (0, 0.0))
    if locked_until > now:
        wait_s = int(locked_until - now) + 1
        raise HTTPException(status_code=429, detail=f"Too many failed attempts. Try again in {wait_s}s.")

    with get_db() as conn:
        if not _is_admin_configured(conn):
            raise HTTPException(status_code=400, detail="Admin password not configured yet.")
        salt_hex = _get_setting(conn, "admin_salt") or ""
        saved_hash = _get_setting(conn, "admin_hash") or ""
        secret_hex = _get_setting(conn, "session_secret") or ""

    candidate_hash = _hash_password(password.strip(), salt_hex)
    if not hmac.compare_digest(candidate_hash, saved_hash):
        fails += 1
        if fails >= MAX_LOGIN_ATTEMPTS:
            _LOGIN_FAILURES[client_ip] = (0, now + LOCKOUT_SECONDS)
            raise HTTPException(
                status_code=429,
                detail=f"Too many failed attempts. Locked for {LOCKOUT_SECONDS}s.",
            )
        _LOGIN_FAILURES[client_ip] = (fails, 0.0)
        raise HTTPException(status_code=401, detail="Invalid Admin password.")

    _LOGIN_FAILURES.pop(client_ip, None)
    _set_admin_cookie(response, secret_hex)
    return {"authenticated": True}


@app.post("/api/admin/logout")
def admin_logout(response: Response) -> dict:
    """Lock the Admin session."""
    response.delete_cookie(ADMIN_COOKIE_NAME, path="/")
    return {"authenticated": False}


@app.post("/api/admin/face", dependencies=[Depends(require_admin)])
async def register_admin_face(
    file: UploadFile | None = File(None),
    image_base64: str | None = Form(None),
) -> dict:
    """Admin-only: Register or update the Admin face profile (stored separately from regular people)."""
    ensure_storage()
    _, rgb_image = await read_image_payload(file, image_base64)
    locations = face_recognition.face_locations(rgb_image, model="hog")
    if not locations:
        raise HTTPException(status_code=400, detail="No face detected. Face the camera clearly.")
    if len(locations) > 1:
        raise HTTPException(status_code=400, detail="Multiple faces detected. Only the Admin should be in frame.")

    encodings = face_recognition.face_encodings(rgb_image, known_face_locations=locations)
    feature_map = extract_facial_feature_map(rgb_image, locations[0])
    if not encodings or not feature_map:
        raise HTTPException(status_code=400, detail="Could not extract Admin facial features.")

    with get_db() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO settings (key, value) VALUES ('admin_encoding', ?)",
            (json.dumps(encodings[0].tolist()),),
        )
        conn.execute(
            "INSERT OR REPLACE INTO settings (key, value) VALUES ('admin_feature_map', ?)",
            (json.dumps(feature_map),),
        )
        conn.commit()
    return {"face_configured": True}


@app.post("/api/admin/face-login")
def admin_face_login(
    request: Request,
    response: Response,
    frames_base64: str | None = Form(None),
    challenge_token: str | None = Form(None),
) -> dict:
    """Unlock Admin session using liveness-verified Admin face scan."""
    ensure_storage()
    client_ip = request.client.host if request.client else "local"
    now = time.time()
    expired_failures = [ip for ip, (_, until) in _LOGIN_FAILURES.items() if until and until < now]
    for ip in expired_failures:
        _LOGIN_FAILURES.pop(ip, None)
    fails, locked_until = _LOGIN_FAILURES.get(client_ip, (0, 0.0))
    if locked_until > now:
        wait_s = int(locked_until - now) + 1
        raise HTTPException(status_code=429, detail=f"Too many failed attempts. Try again in {wait_s}s.")

    if not frames_base64:
        raise HTTPException(status_code=400, detail="Live multi-frame capture is required for Admin face unlock.")

    if challenge_token:
        entry = _ACTIVE_CHALLENGES.pop(challenge_token, None)
        if not entry or entry[1] < time.time():
            raise HTTPException(status_code=400, detail="Liveness challenge expired or invalid. Please retry.")

    with get_db() as conn:
        if not _is_admin_configured(conn):
            raise HTTPException(status_code=400, detail="Set up Admin password first.")
        enc_json = _get_setting(conn, "admin_encoding")
        fmap_json = _get_setting(conn, "admin_feature_map")
        secret_hex = _get_setting(conn, "session_secret") or ""

    if not enc_json:
        raise HTTPException(status_code=400, detail="Admin face is not registered yet. Unlock with password and register Admin face.")

    try:
        frame_list = json.loads(frames_base64)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid frames_base64 JSON payload.") from exc
    if not isinstance(frame_list, list):
        raise HTTPException(status_code=400, detail="frames_base64 must be a JSON array.")
    if len(frame_list) > MAX_LIVENESS_FRAMES:
        frame_list = frame_list[:MAX_LIVENESS_FRAMES]

    decoded_frames = [decode_base64_image(f)[1] for f in frame_list]
    is_live, liveness_score, reason, rep = verify_liveness(decoded_frames)
    if not is_live:
        raise HTTPException(status_code=403, detail=reason)

    admin_enc = np.array(json.loads(enc_json))
    admin_fmap = json.loads(fmap_json or "{}")
    dist = float(face_recognition.face_distance([admin_enc], rep["encoding"])[0])
    fmap_diff = compare_feature_maps(admin_fmap, rep["feature_map"])

    if dist > ADMIN_FACE_TOLERANCE or (admin_fmap and fmap_diff > FEATURE_MAP_TOLERANCE):
        fails += 1
        if fails >= MAX_LOGIN_ATTEMPTS:
            _LOGIN_FAILURES[client_ip] = (0, now + LOCKOUT_SECONDS)
            raise HTTPException(status_code=429, detail=f"Too many failed attempts. Locked for {LOCKOUT_SECONDS}s.")
        _LOGIN_FAILURES[client_ip] = (fails, 0.0)
        raise HTTPException(status_code=401, detail="Face did not match the registered Admin profile.")

    _LOGIN_FAILURES.pop(client_ip, None)
    _set_admin_cookie(response, secret_hex)
    confidence = round(max(0.0, (1.0 - dist)) * 100.0, 1)
    return {"authenticated": True, "liveness_score": liveness_score, "confidence": confidence}


# --- Core Health & Liveness ---

@app.get("/api/health")
def health() -> dict:
    """Return service health and summary counts."""
    ensure_storage()
    today_str = date.today().isoformat()
    with get_db() as conn:
        people_count = conn.execute("SELECT COUNT(*) FROM people").fetchone()[0]
        today_count = conn.execute(
            "SELECT COUNT(*) FROM attendance WHERE date = ?", (today_str,)
        ).fetchone()[0]
    return {
        "status": "ok",
        "people_count": people_count,
        "today_attendance_count": today_count,
        "date": today_str,
        "liveness_required": True,
    }


@app.get("/api/liveness/challenge")
def create_liveness_challenge() -> dict:
    """Issue a short-lived liveness challenge token for live attendance capture."""
    now = time.time()
    expired = [k for k, (_, exp) in _ACTIVE_CHALLENGES.items() if exp < now]
    for k in expired:
        _ACTIVE_CHALLENGES.pop(k, None)

    token = secrets.token_urlsafe(16)
    prompt = "Blink naturally once and slightly move your head"
    _ACTIVE_CHALLENGES[token] = (prompt, now + CHALLENGE_TTL_SECONDS)
    return {
        "challenge_token": token,
        "prompt": prompt,
        "min_frames": MIN_LIVENESS_FRAMES,
        "expires_in": CHALLENGE_TTL_SECONDS,
    }


# --- Admin-Protected Enrollment & Template Management ---

@app.post("/api/enroll", dependencies=[Depends(require_admin)])
async def enroll_person(
    name: str = Form(...),
    identifier: str = Form(""),
    file: UploadFile | None = File(None),
    image_base64: str | None = Form(None),
) -> dict:
    """Admin-only: Enroll a person's face, 128-d encoding, and invariant facial feature map."""
    ensure_storage()
    clean_name = name.strip()
    clean_id = identifier.strip()
    if not clean_name:
        raise HTTPException(status_code=400, detail="Name is required.")

    raw_bytes, rgb_image = await read_image_payload(file, image_base64)
    locations = face_recognition.face_locations(rgb_image, model="hog")
    if not locations:
        raise HTTPException(status_code=400, detail="No face detected. Ensure good lighting and face the camera.")
    if len(locations) > 1:
        raise HTTPException(status_code=400, detail="Multiple faces detected. Enroll one person at a time.")

    encodings = face_recognition.face_encodings(rgb_image, known_face_locations=locations)
    if not encodings:
        raise HTTPException(status_code=400, detail="Could not extract facial features.")

    feature_map = extract_facial_feature_map(rgb_image, locations[0])
    if not feature_map:
        raise HTTPException(status_code=400, detail="Could not map facial landmarks. Face the camera clearly.")

    # Prevent enrolling the same face twice under different IDs
    with get_db() as conn:
        existing_rows = conn.execute(
            """
            SELECT p.id, p.name, COALESCE(t.encoding, p.encoding) AS enc
            FROM people p
            LEFT JOIN face_templates t ON t.person_id = p.id
            """
        ).fetchall()
    if existing_rows:
        known_encs = [np.array(json.loads(r["enc"])) for r in existing_rows]
        dists = face_recognition.face_distance(known_encs, encodings[0])
        min_idx = int(np.argmin(dists))
        if float(dists[min_idx]) <= DUPLICATE_ENROLL_TOLERANCE:
            existing_name = existing_rows[min_idx]["name"]
            raise HTTPException(
                status_code=409,
                detail=f"This face is already enrolled as {existing_name}. Use '+ Add Look' to update their appearance.",
            )

    person_id = uuid.uuid4().hex[:12]
    template_id = uuid.uuid4().hex[:12]
    photo_filename = save_face_thumbnail(raw_bytes, locations[0], person_id)
    now_iso = datetime.now().isoformat(timespec="seconds")
    enc_json = json.dumps(encodings[0].tolist())
    fmap_json = json.dumps(feature_map)

    with get_db() as conn:
        conn.execute(
            """
            INSERT INTO people (id, name, identifier, encoding, feature_map, photo_filename, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (person_id, clean_name, clean_id, enc_json, fmap_json, photo_filename, now_iso),
        )
        conn.execute(
            """
            INSERT INTO face_templates (id, person_id, encoding, feature_map, label, created_at)
            VALUES (?, ?, ?, ?, 'primary', ?)
            """,
            (template_id, person_id, enc_json, fmap_json, now_iso),
        )
        conn.commit()

    return {
        "person": {
            "id": person_id,
            "name": clean_name,
            "identifier": clean_id,
            "photo_url": f"/api/faces/{photo_filename}",
            "feature_map": feature_map,
            "template_count": 1,
            "created_at": now_iso,
        }
    }


@app.post("/api/people/{person_id}/templates", dependencies=[Depends(require_admin)])
async def add_face_template(
    person_id: str,
    label: str = Form("look_update"),
    file: UploadFile | None = File(None),
    image_base64: str | None = Form(None),
) -> dict:
    """Admin-only: Add an additional appearance template (e.g. haircut, shaved, glasses) for a person."""
    ensure_storage()
    with get_db() as conn:
        person = conn.execute("SELECT id, name FROM people WHERE id = ?", (person_id,)).fetchone()
        if not person:
            raise HTTPException(status_code=404, detail="Person not found.")

    _, rgb_image = await read_image_payload(file, image_base64)
    locations = face_recognition.face_locations(rgb_image, model="hog")
    if len(locations) != 1:
        raise HTTPException(status_code=400, detail="Provide a clear image with exactly one face.")

    encodings = face_recognition.face_encodings(rgb_image, known_face_locations=locations)
    feature_map = extract_facial_feature_map(rgb_image, locations[0])
    if not encodings or not feature_map:
        raise HTTPException(status_code=400, detail="Could not extract facial features from image.")

    template_id = uuid.uuid4().hex[:12]
    now_iso = datetime.now().isoformat(timespec="seconds")
    clean_label = (label or "look_update").strip()[:40]

    with get_db() as conn:
        conn.execute(
            """
            INSERT INTO face_templates (id, person_id, encoding, feature_map, label, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (template_id, person_id, json.dumps(encodings[0].tolist()), json.dumps(feature_map), clean_label, now_iso),
        )
        count = conn.execute("SELECT COUNT(*) FROM face_templates WHERE person_id = ?", (person_id,)).fetchone()[0]
        conn.commit()

    return {"person_id": person_id, "template_id": template_id, "label": clean_label, "template_count": count}


# --- Recognition & Daily Attendance ---

@app.post("/api/recognize")
async def recognize_and_mark(
    request: Request,
    response: Response,
    file: UploadFile | None = File(None),
    image_base64: str | None = Form(None),
    frames_base64: str | None = Form(None),
    challenge_token: str | None = Form(None),
) -> dict:
    """Verify live liveness, auto-unlock Admin if Admin face matches, and mark daily attendance."""
    ensure_storage()

    if file is not None or (image_base64 and not frames_base64):
        raise HTTPException(
            status_code=400,
            detail="Static photos are not accepted for attendance. Use the live camera liveness scan.",
        )

    if not frames_base64:
        raise HTTPException(
            status_code=400,
            detail="Live multi-frame capture (frames_base64) is required for attendance.",
        )

    if challenge_token:
        entry = _ACTIVE_CHALLENGES.pop(challenge_token, None)
        if not entry or entry[1] < time.time():
            raise HTTPException(status_code=400, detail="Liveness challenge expired or invalid. Please retry.")

    try:
        frame_list = json.loads(frames_base64)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid frames_base64 JSON payload.") from exc

    if not isinstance(frame_list, list):
        raise HTTPException(status_code=400, detail="frames_base64 must be a JSON array of frames.")

    if len(frame_list) > MAX_LIVENESS_FRAMES:
        frame_list = frame_list[:MAX_LIVENESS_FRAMES]

    with get_db() as conn:
        people_rows = conn.execute(
            "SELECT id, name, identifier, encoding, feature_map, photo_filename FROM people"
        ).fetchall()
        template_rows = conn.execute(
            "SELECT person_id, encoding, feature_map FROM face_templates"
        ).fetchall()
        admin_enc_json = _get_setting(conn, "admin_encoding")
        admin_fmap_json = _get_setting(conn, "admin_feature_map")
        secret_hex = _get_setting(conn, "session_secret") or ""

    if not people_rows and not admin_enc_json:
        raise HTTPException(status_code=400, detail="No enrolled faces yet. Enroll at least one person first.")

    decoded_frames = [decode_base64_image(f)[1] for f in frame_list]
    is_live, liveness_score, reason, rep = verify_liveness(decoded_frames)
    if not is_live:
        raise HTTPException(status_code=403, detail=reason)

    encoding = rep["encoding"]
    live_fmap = rep["feature_map"]
    loc = rep["location"]
    today_str = date.today().isoformat()
    now_iso = datetime.now().isoformat(timespec="seconds")

    # Auto-unlock Admin if the liveness-verified face matches the registered Admin profile
    admin_unlocked = False
    if admin_enc_json:
        admin_enc = np.array(json.loads(admin_enc_json))
        admin_fmap = json.loads(admin_fmap_json or "{}")
        admin_dist = float(face_recognition.face_distance([admin_enc], encoding)[0])
        admin_fmap_diff = compare_feature_maps(admin_fmap, live_fmap)
        if admin_dist <= ADMIN_FACE_TOLERANCE and (not admin_fmap or admin_fmap_diff <= FEATURE_MAP_TOLERANCE):
            if not _verify_session_token(request.cookies.get(ADMIN_COOKIE_NAME), secret_hex):
                _set_admin_cookie(response, secret_hex)
            admin_unlocked = True

    if not people_rows:
        if admin_unlocked:
            return {
                "matched": [],
                "unmatched_count": 0,
                "admin_unlocked": True,
                "liveness_verified": True,
                "liveness_score": liveness_score,
                "date": today_str,
                "message": "Admin recognized — Admin UI unlocked automatically.",
            }
        return {
            "matched": [],
            "unmatched_count": 1,
            "admin_unlocked": False,
            "liveness_verified": True,
            "liveness_score": liveness_score,
            "date": today_str,
            "message": "Liveness verified, but no enrolled faces yet.",
        }

    # Build candidate template list across all saved templates per person (handles haircuts/shaving)
    people_by_id = {r["id"]: r for r in people_rows}
    candidates: list[tuple[str, np.ndarray, dict[str, float]]] = []
    seen_pids: set[str] = set()
    for t in template_rows:
        pid = t["person_id"]
        if pid in people_by_id:
            candidates.append((pid, np.array(json.loads(t["encoding"])), json.loads(t["feature_map"] or "{}")))
            seen_pids.add(pid)
    for pid, p in people_by_id.items():
        if pid not in seen_pids:
            candidates.append((pid, np.array(json.loads(p["encoding"])), json.loads(p["feature_map"] or "{}")))

    known_encodings = [c[1] for c in candidates]
    distances = face_recognition.face_distance(known_encodings, encoding)
    best_idx = int(np.argmin(distances))
    best_distance = float(distances[best_idx])

    today_str = date.today().isoformat()
    now_iso = datetime.now().isoformat(timespec="seconds")

    if best_distance > FACE_MATCH_TOLERANCE:
        return {
            "matched": [],
            "unmatched_count": 1,
            "admin_unlocked": admin_unlocked,
            "liveness_verified": True,
            "liveness_score": liveness_score,
            "date": today_str,
            "message": (
                "Admin recognized — Admin UI unlocked automatically."
                if admin_unlocked
                else "Liveness verified, but face did not match any enrolled person in database."
            ),
        }

    matched_pid, _, saved_fmap = candidates[best_idx]
    person = people_by_id[matched_pid]
    fmap_diff = compare_feature_maps(saved_fmap, live_fmap)
    if saved_fmap and fmap_diff > FEATURE_MAP_TOLERANCE:
        return {
            "matched": [],
            "unmatched_count": 1,
            "admin_unlocked": admin_unlocked,
            "liveness_verified": True,
            "liveness_score": liveness_score,
            "date": today_str,
            "message": "Facial landmark geometry did not match the saved database profile.",
        }

    confidence = round(max(0.0, (1.0 - best_distance)) * 100.0, 1)
    feature_similarity = round(max(0.0, (1.0 - fmap_diff)) * 100.0, 1)

    with get_db() as conn:
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO attendance (
                id, person_id, person_name, identifier, date, timestamp, status, confidence, feature_similarity, liveness_score
            )
            VALUES (?, ?, ?, ?, ?, ?, 'Present', ?, ?, ?)
            """,
            (
                uuid.uuid4().hex[:12],
                person["id"],
                person["name"],
                person["identifier"],
                today_str,
                now_iso,
                confidence,
                feature_similarity,
                liveness_score,
            ),
        )
        conn.commit()

        if cur.rowcount == 0:
            existing = conn.execute(
                "SELECT timestamp FROM attendance WHERE person_id = ? AND date = ?",
                (person["id"], today_str),
            ).fetchone()
            already_marked = True
            marked_time = existing["timestamp"] if existing else now_iso
        else:
            already_marked = False
            marked_time = now_iso

    return {
        "matched": [
            {
                "person_id": person["id"],
                "name": person["name"],
                "identifier": person["identifier"],
                "photo_url": f"/api/faces/{person['photo_filename']}",
                "confidence": confidence,
                "feature_similarity": feature_similarity,
                "liveness_score": liveness_score,
                "already_marked": already_marked,
                "timestamp": marked_time,
                "box": {"top": loc[0], "right": loc[1], "bottom": loc[2], "left": loc[3]},
            }
        ],
        "unmatched_count": 0,
        "admin_unlocked": admin_unlocked,
        "liveness_verified": True,
        "liveness_score": liveness_score,
        "date": today_str,
    }


@app.get("/api/people")
def list_people() -> dict:
    """List all enrolled people with their mapped facial feature summary and template count."""
    ensure_storage()
    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT p.id, p.name, p.identifier, p.feature_map, p.photo_filename, p.created_at,
                   COUNT(t.id) AS template_count
            FROM people p
            LEFT JOIN face_templates t ON t.person_id = p.id
            GROUP BY p.id
            ORDER BY p.created_at DESC
            """
        ).fetchall()
    return {
        "people": [
            {
                "id": r["id"],
                "name": r["name"],
                "identifier": r["identifier"],
                "photo_url": f"/api/faces/{r['photo_filename']}",
                "feature_map": json.loads(r["feature_map"] or "{}"),
                "template_count": max(1, r["template_count"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]
    }


@app.delete("/api/people/{person_id}", dependencies=[Depends(require_admin)])
def delete_person(person_id: str) -> dict:
    """Admin-only: Delete an enrolled person, their face templates, and thumbnail."""
    ensure_storage()
    with get_db() as conn:
        row = conn.execute("SELECT photo_filename FROM people WHERE id = ?", (person_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Person not found.")
        conn.execute("DELETE FROM face_templates WHERE person_id = ?", (person_id,))
        conn.execute("DELETE FROM people WHERE id = ?", (person_id,))
        conn.commit()
    thumb = FACES_DIR / Path(row["photo_filename"]).name
    if thumb.exists():
        thumb.unlink()
    return {"deleted": person_id}


@app.get("/api/attendance")
def list_attendance(target_date: str | None = Query(None, alias="date")) -> dict:
    """List daily attendance register (Present + Absent) for a specific date."""
    ensure_storage()
    query_date = target_date or date.today().isoformat()
    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT id, person_id, person_name, identifier, date, timestamp, status, confidence, feature_similarity, liveness_score
            FROM attendance
            WHERE date = ?
            ORDER BY timestamp DESC
            """,
            (query_date,),
        ).fetchall()
        enrolled_rows = conn.execute(
            "SELECT id, name, identifier FROM people ORDER BY name ASC"
        ).fetchall()

    records = [dict(r) for r in rows]
    present_ids = {r["person_id"] for r in records}
    absent = [
        {
            "person_id": p["id"],
            "person_name": p["name"],
            "identifier": p["identifier"],
            "date": query_date,
            "timestamp": "",
            "status": "Absent",
            "confidence": 0.0,
            "feature_similarity": 0.0,
            "liveness_score": 0.0,
        }
        for p in enrolled_rows
        if p["id"] not in present_ids
    ]

    return {
        "date": query_date,
        "total_enrolled": len(enrolled_rows),
        "present_count": len(records),
        "absent_count": len(absent),
        "records": records,
        "absent": absent,
    }


@app.get("/api/attendance/dates")
def list_attendance_dates() -> dict:
    """Return all dates that have saved attendance logs in the database."""
    ensure_storage()
    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT date, COUNT(*) AS present_count
            FROM attendance
            GROUP BY date
            ORDER BY date DESC
            LIMIT 60
            """
        ).fetchall()
    return {"dates": [dict(r) for r in rows]}


@app.get("/api/attendance/person/{person_id}")
def get_person_attendance_history(person_id: str) -> dict:
    """Retrieve all saved attendance records for a specific person."""
    ensure_storage()
    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT id, person_id, person_name, identifier, date, timestamp, status, confidence, feature_similarity, liveness_score
            FROM attendance
            WHERE person_id = ?
            ORDER BY date DESC, timestamp DESC
            """,
            (person_id,),
        ).fetchall()
    return {"person_id": person_id, "records": [dict(r) for r in rows]}


@app.delete("/api/attendance/{record_id}", dependencies=[Depends(require_admin)])
def delete_attendance_record(record_id: str) -> dict:
    """Admin-only: Delete a specific attendance log record from the database."""
    ensure_storage()
    with get_db() as conn:
        cur = conn.execute("DELETE FROM attendance WHERE id = ?", (record_id,))
        conn.commit()
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Attendance record not found.")
    return {"deleted": record_id}


@app.get("/api/attendance/export", dependencies=[Depends(require_admin)])
def export_attendance_csv(target_date: str | None = Query(None, alias="date")) -> StreamingResponse:
    """Admin-only: Export daily attendance register (Present + Absent) as CSV."""
    data = list_attendance(target_date=target_date)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        ["Date", "Name", "ID", "Status", "Match (%)", "Feature Match (%)", "Liveness (%)", "Check-In Timestamp"]
    )
    for rec in data["records"] + data["absent"]:
        writer.writerow(
            [
                rec["date"],
                rec["person_name"],
                rec["identifier"],
                rec["status"],
                rec["confidence"],
                rec.get("feature_similarity", 0.0),
                rec.get("liveness_score", 0.0),
                rec["timestamp"],
            ]
        )
    output.seek(0)
    filename = f"attendance-{data['date']}.csv"
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


def _style_excel_header(ws, row_idx: int = 1) -> None:
    """Apply clean header styling and auto-fit column widths on an openpyxl worksheet."""
    header_fill = PatternFill(start_color="18181B", end_color="18181B", fill_type="solid")
    header_font = Font(bold=True, color="FAFAFA", size=11)
    for cell in ws[row_idx]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="left", vertical="center")
    ws.freeze_panes = f"A{row_idx + 1}"


def _autofit_columns(ws) -> None:
    for col_idx, col_cells in enumerate(ws.columns, start=1):
        max_len = max((len(str(c.value or "")) for c in col_cells), default=10)
        ws.column_dimensions[get_column_letter(col_idx)].width = min(max(max_len + 4, 10), 34)


@app.get("/api/attendance/export/excel", dependencies=[Depends(require_admin)])
def export_attendance_excel(
    mode: str = Query("daily", pattern="^(daily|monthly)$"),
    target_date: str | None = Query(None, alias="date"),
    month: str | None = Query(None),
) -> StreamingResponse:
    """Admin-only: Export Daily or Monthly attendance register as an Excel (.xlsx) workbook."""
    ensure_storage()
    wb = Workbook()
    present_fill = PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid")
    present_font = Font(color="166534", bold=True)
    absent_fill = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")
    absent_font = Font(color="991B1B", bold=True)

    if mode == "daily":
        data = list_attendance(target_date=target_date)
        ws = wb.active
        ws.title = "Daily Register"
        ws.append(
            ["Date", "Name", "ID / Dept", "Status", "Match (%)", "Feature Match (%)", "Liveness (%)", "Check-In Timestamp"]
        )
        _style_excel_header(ws, 1)

        for rec in data["records"] + data["absent"]:
            ws.append(
                [
                    rec["date"],
                    rec["person_name"],
                    rec["identifier"] or "—",
                    rec["status"],
                    rec["confidence"] if rec["status"] == "Present" else 0,
                    rec.get("feature_similarity", 0.0) if rec["status"] == "Present" else 0,
                    rec.get("liveness_score", 0.0) if rec["status"] == "Present" else 0,
                    rec["timestamp"] or "—",
                ]
            )
            status_cell = ws.cell(row=ws.max_row, column=4)
            if rec["status"] == "Present":
                status_cell.fill = present_fill
                status_cell.font = present_font
            else:
                status_cell.fill = absent_fill
                status_cell.font = absent_font

        _autofit_columns(ws)
        filename = f"attendance-{data['date']}.xlsx"
    else:
        target_month = (month or (target_date[:7] if target_date else date.today().strftime("%Y-%m"))).strip()
        try:
            year_num, month_num = map(int, target_month.split("-"))
            days_in_month = calendar.monthrange(year_num, month_num)[1]
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid month format. Use YYYY-MM.") from exc

        month_prefix = f"{year_num:04d}-{month_num:02d}"
        with get_db() as conn:
            log_rows = conn.execute(
                """
                SELECT id, person_id, person_name, identifier, date, timestamp, status, confidence, feature_similarity, liveness_score
                FROM attendance
                WHERE date LIKE ?
                ORDER BY date ASC, timestamp ASC
                """,
                (f"{month_prefix}-%",),
            ).fetchall()
            enrolled_rows = conn.execute(
                "SELECT id, name, identifier FROM people ORDER BY name ASC"
            ).fetchall()

        # Collect all people (currently enrolled + anyone with logs in this month)
        people_meta: dict[str, tuple[str, str]] = {
            r["id"]: (r["name"], r["identifier"]) for r in enrolled_rows
        }
        present_by_person_date: dict[tuple[str, str], dict] = {}
        active_dates: set[str] = set()
        for r in log_rows:
            pid = r["person_id"]
            if pid not in people_meta:
                people_meta[pid] = (r["person_name"], r["identifier"])
            present_by_person_date[(pid, r["date"])] = dict(r)
            active_dates.add(r["date"])

        day_strs = [f"{month_prefix}-{d:02d}" for d in range(1, days_in_month + 1)]
        total_active_days = len(active_dates)

        # Sheet 1: Monthly Summary Matrix
        ws_sum = wb.active
        ws_sum.title = "Monthly Summary"
        ws_sum.append(
            ["Name", "ID / Dept", "Days Present", "Active Days", "Attendance (%)"]
            + [f"{d:02d}" for d in range(1, days_in_month + 1)]
        )
        _style_excel_header(ws_sum, 1)

        for pid, (pname, pident) in sorted(people_meta.items(), key=lambda x: x[1][0].lower()):
            days_present = sum(1 for ds in day_strs if (pid, ds) in present_by_person_date)
            pct = round((days_present / total_active_days) * 100.0, 1) if total_active_days else 0.0
            day_marks = []
            for ds in day_strs:
                if (pid, ds) in present_by_person_date:
                    day_marks.append("P")
                elif ds in active_dates:
                    day_marks.append("A")
                else:
                    day_marks.append("—")
            ws_sum.append([pname, pident or "—", days_present, total_active_days, pct] + day_marks)
            row_idx = ws_sum.max_row
            for col_offset, mark in enumerate(day_marks, start=6):
                c = ws_sum.cell(row=row_idx, column=col_offset)
                c.alignment = Alignment(horizontal="center")
                if mark == "P":
                    c.fill = present_fill
                    c.font = present_font
                elif mark == "A":
                    c.fill = absent_fill
                    c.font = absent_font

        _autofit_columns(ws_sum)

        # Sheet 2: Detailed Check-In Logs
        ws_det = wb.create_sheet("Detailed Logs")
        ws_det.append(
            ["Date", "Name", "ID / Dept", "Status", "Match (%)", "Feature Match (%)", "Liveness (%)", "Check-In Timestamp"]
        )
        _style_excel_header(ws_det, 1)
        for r in log_rows:
            ws_det.append(
                [
                    r["date"],
                    r["person_name"],
                    r["identifier"] or "—",
                    r["status"],
                    r["confidence"],
                    r["feature_similarity"],
                    r["liveness_score"],
                    r["timestamp"],
                ]
            )
        _autofit_columns(ws_det)
        filename = f"attendance-{month_prefix}.xlsx"

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


if __name__ == "__main__":
    import uvicorn

    ensure_storage()
    uvicorn.run(app, host="127.0.0.1", port=8010)
