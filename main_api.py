"""
Smart Memory Assistant — FastAPI Backend
=========================================
Wraps existing AI modules (Whisper, Groq, MTCNN, FaceNet, MongoDB) into
REST API endpoints for the web dashboard. Models are preloaded ONCE at startup.

Author: Smart Memory Assistant
Date: 2026
"""

import os
import sys
import base64
import uuid
import tempfile
import logging
import shutil
import stat
from pathlib import Path
from datetime import datetime
from typing import Optional, List

import cv2
import numpy as np
from dotenv import load_dotenv

# ── FastAPI & server imports ──────────────────────────────────────────────────
from fastapi import FastAPI, BackgroundTasks, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.templating import Jinja2Templates
from fastapi import Request
from pydantic import BaseModel

# ── Load .env before anything else ───────────────────────────────────────────
load_dotenv()

# ── Add sub-project directories to sys.path so relative imports work ─────────
BASE_DIR = Path(__file__).parent
FACE_DIR = BASE_DIR / "faceDetect"
AUDIO_DIR = BASE_DIR / "audio_to_text"

sys.path.insert(0, str(FACE_DIR))
sys.path.insert(0, str(AUDIO_DIR))

# ── Import existing modules (DO NOT REWRITE) ─────────────────────────────────
from detector import FaceDetector           # MTCNN face detection
from embedder import FaceEmbedder           # FaceNet 512-d embeddings
from recognizer import FaceRecognizer       # Cosine similarity matching
from database import FaceDatabase           # MongoDB face_embeddings collection
from audio_transcriber import AudioTranscriber  # Whisper transcription
from text_summarizer import TextSummarizer  # Groq LLaMA summarization
import config as face_config                # All thresholds / settings

# ── MongoDB (sessions collection) ─────────────────────────────────────────────
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("smart_memory")

# ═════════════════════════════════════════════════════════════════════════════
# GLOBAL MODEL INSTANCES  (loaded once at startup, reused for every request)
# ═════════════════════════════════════════════════════════════════════════════
face_detector: Optional[FaceDetector] = None
face_embedder: Optional[FaceEmbedder] = None
face_recognizer: Optional[FaceRecognizer] = None
face_db: Optional[FaceDatabase] = None
audio_transcriber: Optional[AudioTranscriber] = None
text_summarizer: Optional[TextSummarizer] = None
sessions_collection = None   # MongoDB sessions collection
mongo_client = None          # Raw MongoClient for sessions

# Model readiness flags  (used by /health)
_whisper_ok = False
_groq_ok = False
_mongo_ok = False

# ═════════════════════════════════════════════════════════════════════════════
# FASTAPI APP SETUP
# ═════════════════════════════════════════════════════════════════════════════
app = FastAPI(
    title="Smart Memory Assistant API",
    description="AI-powered face recognition + conversation memory system",
    version="1.0.0",
)

# ── CORS — allow browser at any localhost port during development ──────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5500",
        "http://localhost:8000",
        "http://127.0.0.1:5500",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:8000",
        "*",   # open for dev — restrict in production
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Static files & templates ──────────────────────────────────────────────
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"
STATIC_DIR.mkdir(exist_ok=True)
TEMPLATES_DIR.mkdir(exist_ok=True)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

# ── Temp directory for audio processing ──────────────────────────────────
TEMP_DIR = BASE_DIR / "temp_audio"
TEMP_DIR.mkdir(exist_ok=True)


def _ensure_ffmpeg_available() -> Optional[str]:
    """
    Ensure the `ffmpeg` CLI command is available for Whisper.

    Whisper launches `ffmpeg` as a subprocess by command name, so on Windows
    it fails with WinError 2 when ffmpeg.exe is not on PATH.
    """
    existing = shutil.which("ffmpeg")
    if existing:
        return existing

    try:
        import imageio_ffmpeg
        bundled = Path(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        return None

    if not bundled.exists():
        return None

    runtime_bin = BASE_DIR / ".runtime_bin"
    runtime_bin.mkdir(exist_ok=True)

    shim_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    shim = runtime_bin / shim_name

    try:
        if (not shim.exists()) or (shim.stat().st_size != bundled.stat().st_size):
            shutil.copy2(str(bundled), str(shim))
        if os.name != "nt":
            shim.chmod(shim.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    except Exception:
        return None

    os.environ["PATH"] = f"{runtime_bin}{os.pathsep}{os.environ.get('PATH', '')}"
    return shutil.which("ffmpeg")


# ═════════════════════════════════════════════════════════════════════════════
# STARTUP EVENT — preload all heavy models ONCE
# ═════════════════════════════════════════════════════════════════════════════
@app.on_event("startup")
async def startup_event():
    """
    Initialize all AI models and database connections at server startup.
    This prevents cold-start latency on the first API request.
    """
    global face_detector, face_embedder, face_recognizer, face_db
    global audio_transcriber, text_summarizer
    global sessions_collection, mongo_client
    global _whisper_ok, _groq_ok, _mongo_ok

    logger.info("=" * 60)
    logger.info("  Smart Memory Assistant — Starting Up")
    logger.info("=" * 60)

    # ── 1. Face Detection (MTCNN) ─────────────────────────────────────────
    try:
        logger.info("Loading MTCNN face detector...")
        face_detector = FaceDetector()
        logger.info("✓ MTCNN loaded")
    except Exception as e:
        logger.error(f"✗ MTCNN failed: {e}")

    # ── 2. Face Embedder (FaceNet) ────────────────────────────────────────
    try:
        logger.info("Loading FaceNet embedder (InceptionResnetV1/vggface2)...")
        face_embedder = FaceEmbedder()
        logger.info("✓ FaceNet loaded")
    except Exception as e:
        logger.error(f"✗ FaceNet failed: {e}")

    # ── 3. MongoDB — face_embeddings collection ───────────────────────────
    try:
        logger.info("Connecting to MongoDB (face_embeddings)...")
        face_db = FaceDatabase(uri=os.getenv("MONGODB_URI", face_config.MONGODB_URI))
        connected = face_db.connect()
        if connected:
            face_recognizer = FaceRecognizer(database=face_db)
            _mongo_ok = True
            logger.info("✓ MongoDB (faces) connected")
        else:
            logger.error("✗ MongoDB (faces) connection failed")
    except Exception as e:
        logger.error(f"✗ MongoDB (faces) error: {e}")

    # ── 4. MongoDB — sessions collection ─────────────────────────────────
    try:
        logger.info("Connecting to MongoDB (sessions)...")
        mongo_uri = os.getenv("MONGODB_URI", face_config.MONGODB_URI)
        use_tls = mongo_uri.startswith("mongodb+srv://")
        client_kwargs = {"serverSelectionTimeoutMS": 10000}
        if use_tls:
            import certifi
            client_kwargs.update({
                "tls": True,
                "tlsAllowInvalidCertificates": True,
                "tlsCAFile": certifi.where(),
            })
        mongo_client = MongoClient(mongo_uri, **client_kwargs)
        mongo_client.admin.command("ping")
        sessions_collection = mongo_client[face_config.MONGODB_DATABASE]["sessions"]
        sessions_collection.create_index([("person_id", 1)])
        logger.info("✓ MongoDB (sessions) connected")
    except Exception as e:
        logger.error(f"✗ MongoDB (sessions) error: {e}")

    # ── 5. Whisper Audio Transcriber ──────────────────────────────────────
    try:
        ffmpeg_path = _ensure_ffmpeg_available()
        if ffmpeg_path:
            logger.info(f"ffmpeg available: {ffmpeg_path}")
        else:
            logger.warning("ffmpeg not found. Install with: winget install Gyan.FFmpeg")

        model_size = os.getenv("WHISPER_MODEL", "base")
        logger.info(f"Loading Whisper model '{model_size}'...")
        audio_transcriber = AudioTranscriber(model_name=model_size, device="cpu")
        _whisper_ok = True
        logger.info("✓ Whisper loaded")
    except Exception as e:
        logger.error(f"✗ Whisper failed: {e}")

    # ── 6. Groq LLaMA Summarizer ──────────────────────────────────────────
    try:
        groq_key = os.getenv("GROQ_API_KEY")
        if not groq_key or groq_key.strip().lower().startswith("your_"):
            raise ValueError("GROQ_API_KEY not set in .env")
        logger.info("Initializing Groq LLaMA summarizer...")
        text_summarizer = TextSummarizer(api_key=groq_key)
        _groq_ok = True
        logger.info("✓ Groq summarizer ready")
    except Exception as e:
        logger.error(f"✗ Groq failed: {e}")

    logger.info("=" * 60)
    logger.info("  Startup complete — API available at http://localhost:8000")
    logger.info("=" * 60)


@app.on_event("shutdown")
async def shutdown_event():
    """Clean up database connections on server shutdown."""
    if face_db:
        face_db.disconnect()
    if mongo_client:
        mongo_client.close()
    # Remove temp audio files
    try:
        shutil.rmtree(str(TEMP_DIR), ignore_errors=True)
    except Exception:
        pass
    logger.info("Server shutdown complete.")


# ═════════════════════════════════════════════════════════════════════════════
# PYDANTIC REQUEST / RESPONSE MODELS
# ═════════════════════════════════════════════════════════════════════════════

class FrameRequest(BaseModel):
    """Base64-encoded JPEG frame from the browser webcam."""
    image_base64: str  # data:image/jpeg;base64,... OR raw base64

class SummarizeRequest(BaseModel):
    """Request body for the summarize endpoint."""
    transcript: str
    person_id: Optional[str] = None
    person_name: Optional[str] = None

class RegisterRequest(BaseModel):
    """Request body for face registration."""
    name: str
    role: Optional[str] = ""
    image_base64: str  # captured webcam snapshot


# ═════════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ═════════════════════════════════════════════════════════════════════════════

def decode_base64_image(image_base64: str) -> np.ndarray:
    """
    Decode a base64 image string (with or without data-URI prefix)
    into an OpenCV BGR numpy array.
    """
    # Strip the data-URI prefix if present (data:image/jpeg;base64,...)
    if "," in image_base64:
        image_base64 = image_base64.split(",", 1)[1]

    img_bytes = base64.b64decode(image_base64)
    np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if frame is None:
        raise ValueError("Could not decode image — invalid base64 or corrupt data")
    return frame


def encode_frame_to_base64(frame: np.ndarray) -> str:
    """Encode an OpenCV BGR frame to a base64 JPEG string."""
    _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return base64.b64encode(buffer).decode("utf-8")


def draw_bounding_box(frame: np.ndarray, box: list, name: str, confidence: float) -> np.ndarray:
    """
    Draw a bounding box with name label on the frame.
    Green = recognized, Orange = unknown.
    """
    x, y, w, h = box
    color = (0, 255, 100) if name != "Unknown" else (0, 165, 255)
    thickness = 2

    # Rectangle
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)

    # Label background
    label = f"{name}  {confidence:.0%}"
    (lw, lh), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(frame, (x, y - lh - baseline - 8), (x + lw + 8, y), color, cv2.FILLED)

    # Label text
    cv2.putText(frame, label, (x + 4, y - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return frame


def _ok_response(data=None, message: str = "success") -> dict:
    """Standard success response envelope."""
    return {"success": True, "data": data, "error": None, "message": message}


def _err_response(error: str, data=None) -> dict:
    """Standard error response envelope."""
    return {"success": False, "data": data, "error": error, "message": "error"}


# ═════════════════════════════════════════════════════════════════════════════
# ROUTES
# ═════════════════════════════════════════════════════════════════════════════

# ── Dashboard (serve index.html) ──────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def serve_dashboard(request: Request):
    """Serve the main dashboard HTML file."""
    html_path = TEMPLATES_DIR / "index.html"
    if html_path.exists():
        return FileResponse(str(html_path))
    return HTMLResponse("<h1>index.html not found in templates/</h1>", status_code=404)


# ── Health Check ──────────────────────────────────────────────────────────
@app.get("/health")
async def health_check():
    """
    Return readiness of all subsystems.
    Used by the dashboard status bar (auto-refreshed every 30 s).
    """
    return _ok_response({
        "status": "ok",
        "models": {
            "whisper": "ready" if _whisper_ok else "unavailable",
            "groq":    "ready" if _groq_ok    else "unavailable",
            "mongodb": "ready" if _mongo_ok   else "unavailable",
        },
        "timestamp": datetime.utcnow().isoformat(),
    })


# ═════════════════════════════════════════════════════════════════════════════
# FACE ENDPOINTS
# ═════════════════════════════════════════════════════════════════════════════

@app.post("/api/face/register")
async def register_face(body: RegisterRequest):
    """
    Register a new person:
      1. Decode base64 webcam snapshot
      2. Detect largest face with MTCNN
      3. Generate 512-d FaceNet embedding
      4. Store in MongoDB face_embeddings collection
    """
    if not face_detector or not face_embedder or not face_db:
        raise HTTPException(503, detail="Face recognition models not loaded")

    name = body.name.strip()
    if not name:
        raise HTTPException(400, detail="Name cannot be empty")

    try:
        # Decode image
        frame = decode_base64_image(body.image_base64)

        # Detect face
        detections = face_detector.detect_faces(frame)
        if not detections:
            return _err_response("No face detected in the captured photo. Please retake.")

        # Use largest face
        face_det = face_detector.get_largest_face(detections)
        if not face_detector.validate_detection(face_det):
            return _err_response("Face confidence too low. Please use better lighting.")

        # Crop face region
        x, y, w, h = face_det["box"]
        x, y = max(0, x), max(0, y)
        face_crop = frame[y:y + h, x:x + w]

        # Generate embedding
        face_tensor = face_embedder.preprocess_face(face_crop)
        embedding = face_embedder.generate_embedding(face_tensor)

        # Save to MongoDB
        stored = face_db.store_embedding(
            name=f"{name}|{body.role}",  # encode role in name field
            embedding=embedding,
            check_duplicates=True,
        )

        if not stored:
            return _err_response("Could not save — possibly a duplicate face already registered.")

        return _ok_response({
            "name": name,
            "role": body.role,
            "embedding_size": len(embedding),
            "message": f"'{name}' registered successfully",
        }, message="registered")

    except ValueError as e:
        return _err_response(str(e))
    except Exception as e:
        logger.error(f"register_face error: {e}", exc_info=True)
        raise HTTPException(500, detail=str(e))


@app.post("/api/face/recognize")
async def recognize_face(body: FrameRequest):
    """
    Recognize a face from a webcam frame:
      1. Decode base64 JPEG
      2. Detect face with MTCNN
      3. Generate FaceNet embedding
      4. Match against MongoDB with cosine similarity
      5. Return name, confidence, person_id, annotated frame
    """
    if not face_detector or not face_embedder or not face_recognizer:
        raise HTTPException(503, detail="Face recognition models not loaded")

    try:
        # Decode frame
        frame = decode_base64_image(body.image_base64)

        # Detect faces
        detections = face_detector.detect_faces(frame)
        if not detections:
            return _ok_response({
                "recognized": False,
                "name": "Unknown",
                "role": "",
                "confidence": 0.0,
                "person_id": None,
                "annotated_frame": None,
                "box": None,
            })

        # Get largest face
        face_det = face_detector.get_largest_face(detections)
        box = face_det["box"]

        # Crop + embed
        x, y, w, h = box
        x, y = max(0, x), max(0, y)
        face_crop = frame[y:y + h, x:x + w]
        face_tensor = face_embedder.preprocess_face(face_crop)
        embedding = face_embedder.generate_embedding(face_tensor)

        # Match
        threshold = float(os.getenv("RECOGNITION_THRESHOLD", face_config.RECOGNITION_THRESHOLD))
        best_name, best_sim, _ = face_recognizer.find_best_match(embedding)

        recognized = best_sim >= threshold
        display_name = "Unknown"
        role = ""
        person_id = None

        if recognized and best_name:
            # Name may encode role as "Name|Role"
            parts = best_name.split("|", 1)
            display_name = parts[0]
            role = parts[1] if len(parts) > 1 else ""
            # Use name as stable identifier (slugified)
            person_id = display_name.lower().replace(" ", "_")

        # Draw bounding box on annotated frame
        annotated = draw_bounding_box(frame.copy(), box, display_name, best_sim if recognized else 0.0)
        annotated_b64 = encode_frame_to_base64(annotated)

        return _ok_response({
            "recognized":      recognized,
            "name":            display_name,
            "role":            role,
            "confidence":      round(float(best_sim), 4),
            "person_id":       person_id,
            "annotated_frame": annotated_b64,
            "box":             box,
        })

    except ValueError as e:
        return _err_response(str(e))
    except Exception as e:
        logger.error(f"recognize_face error: {e}", exc_info=True)
        raise HTTPException(500, detail=str(e))


@app.get("/api/persons")
async def list_persons():
    """
    List all registered persons from the face_embeddings collection.
    Returns [{id, name, role, registered_date}]
    """
    if not face_db or not face_db.is_connected():
        raise HTTPException(503, detail="Database not connected")

    try:
        records = face_db.get_all_embeddings()
        persons = []
        seen = set()
        for r in records:
            raw_name = r["name"]
            parts = raw_name.split("|", 1)
            name = parts[0]
            role = parts[1] if len(parts) > 1 else ""
            pid = name.lower().replace(" ", "_")
            if pid not in seen:
                seen.add(pid)
                persons.append({
                    "id":              pid,
                    "name":            name,
                    "role":            role,
                    "registered_date": r.get("date", "").isoformat() if r.get("date") else "",
                })
        return _ok_response(persons)
    except Exception as e:
        logger.error(f"list_persons error: {e}", exc_info=True)
        raise HTTPException(500, detail=str(e))


@app.delete("/api/person/{person_id}")
async def delete_person(person_id: str):
    """
    Delete a person and all their session records.
    """
    if not face_db or not face_db.is_connected():
        raise HTTPException(503, detail="Database not connected")

    try:
        # Reconstruct the name from person_id (reverse slug)
        # We'll do a prefix match since name could have role suffix
        all_records = face_db.collection.find({})
        deleted_faces = 0
        for doc in all_records:
            raw_name = doc.get("name", "")
            name_part = raw_name.split("|")[0]
            if name_part.lower().replace(" ", "_") == person_id:
                face_db.collection.delete_one({"_id": doc["_id"]})
                deleted_faces += 1

        # Delete sessions
        deleted_sessions = 0
        if sessions_collection is not None:
            result = sessions_collection.delete_many({"person_id": person_id})
            deleted_sessions = result.deleted_count

        return _ok_response({
            "person_id":       person_id,
            "deleted_faces":   deleted_faces,
            "deleted_sessions": deleted_sessions,
        }, message="deleted")

    except Exception as e:
        logger.error(f"delete_person error: {e}", exc_info=True)
        raise HTTPException(500, detail=str(e))


# ═════════════════════════════════════════════════════════════════════════════
# AUDIO ENDPOINTS
# ═════════════════════════════════════════════════════════════════════════════

# Formats AudioTranscriber accepts (from audio_transcriber.py)
_WHISPER_SUPPORTED = {'.mp3', '.wav', '.m4a', '.flac', '.ogg', '.wma', '.aac', '.mp4'}


def _convert_to_wav(src: Path) -> Path:
    """
    Convert any audio file to .wav using ffmpeg (bundled with openai-whisper).
    Returns the path to the new .wav file (caller must delete it).
    Raises RuntimeError if ffmpeg is not available or conversion fails.
    """
    import subprocess
    dst = src.with_suffix('.wav')
    try:
        result = subprocess.run(
            ['ffmpeg', '-y', '-i', str(src), '-ar', '16000', '-ac', '1', '-f', 'wav', str(dst)],
            capture_output=True, text=True, timeout=60
        )
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg error: {result.stderr[-300:]}")
        return dst
    except FileNotFoundError:
        raise RuntimeError(
            "ffmpeg not found. Install it: https://ffmpeg.org/download.html  "
            "(it is normally bundled with openai-whisper on Windows)"
        )


@app.post("/api/audio/transcribe")
async def transcribe_audio(audio: UploadFile = File(...)):
    """
    Transcribe an uploaded audio blob (webm / ogg / wav / mp3 …) using Whisper.
    Unsupported formats are auto-converted to WAV via ffmpeg before transcription.
    All temp files are deleted after processing.
    """
    if not audio_transcriber:
        raise HTTPException(503, detail="Whisper model not loaded")

    temp_path = None
    converted_path = None
    try:
        # Determine extension from filename or content-type header
        original_ext = Path(audio.filename).suffix.lower() if audio.filename else ""
        if not original_ext:
            ct = (audio.content_type or "").lower()
            if   "webm" in ct:  original_ext = ".webm"
            elif "ogg"  in ct:  original_ext = ".ogg"
            elif "wav"  in ct:  original_ext = ".wav"
            elif "mp4"  in ct:  original_ext = ".mp4"
            elif "mpeg" in ct:  original_ext = ".mp3"
            elif "flac" in ct:  original_ext = ".flac"
            else:               original_ext = ".webm"   # safest default

        # Save uploaded bytes to a temp file
        temp_name = f"{uuid.uuid4().hex}{original_ext}"
        temp_path = TEMP_DIR / temp_name

        content = await audio.read()
        with open(str(temp_path), "wb") as f:
            f.write(content)

        logger.info(f"Received audio: {original_ext}  {len(content)/1024:.1f} KB")

        # If the format is not natively supported, convert to wav via ffmpeg
        transcribe_path = temp_path
        if original_ext not in _WHISPER_SUPPORTED:
            logger.info(f"Converting {original_ext} → .wav via ffmpeg…")
            converted_path = _convert_to_wav(temp_path)
            transcribe_path = converted_path
            logger.info(f"Conversion done: {converted_path}")

        # Run Whisper transcription
        transcript = audio_transcriber.transcribe_audio(
            file_path=str(transcribe_path),
            task="transcribe",
            verbose=False,
        )

        return _ok_response({"transcript": transcript.strip()})

    except Exception as e:
        logger.error(f"transcribe_audio error: {e}", exc_info=True)
        return _err_response(f"Transcription failed: {str(e)}")
    finally:
        # Always clean up both temp files
        for p in [temp_path, converted_path]:
            if p and p.exists():
                try:
                    p.unlink()
                except Exception:
                    pass


@app.post("/api/audio/summarize")
async def summarize_and_save(body: SummarizeRequest, background_tasks: BackgroundTasks):
    """
    Summarize a transcript using Groq LLaMA and save the session to MongoDB.
    Uses BackgroundTasks to return immediately while saving asynchronously.
    """
    if not text_summarizer:
        raise HTTPException(503, detail="Groq summarizer not loaded")

    try:
        # Run summarization (blocking, but fast on Groq)
        summary = text_summarizer.summarize_to_bullets(
            text=body.transcript,
            max_bullets=8,
            verbose=False,
        )

        # Save session document in background (non-blocking)
        if sessions_collection is not None and body.person_id:
            background_tasks.add_task(
                _save_session,
                person_id=body.person_id,
                person_name=body.person_name or body.person_id,
                transcript=body.transcript,
                summary=summary,
            )

        return _ok_response({
            "summary":    summary,
            "person_id":  body.person_id,
            "saved":      sessions_collection is not None and bool(body.person_id),
        })

    except Exception as e:
        logger.error(f"summarize error: {e}", exc_info=True)
        err_text = str(e)
        if "401" in err_text or "invalid_api_key" in err_text.lower() or "invalid api key" in err_text.lower():
            return _err_response("Summarization failed: invalid GROQ_API_KEY. Update .env with a valid Groq key and restart server.")
        return _err_response(f"Summarization failed: {err_text}")


def _save_session(person_id: str, person_name: str, transcript: str, summary: str):
    """Background task: persist session to MongoDB sessions collection."""
    try:
        doc = {
            "person_id":   person_id,
            "person_name": person_name,
            "transcript":  transcript,
            "summary":     summary,
            "date":        datetime.utcnow(),
        }
        sessions_collection.insert_one(doc)
        logger.info(f"Session saved for person_id={person_id}")
    except Exception as e:
        logger.error(f"_save_session error: {e}")


# ═════════════════════════════════════════════════════════════════════════════
# HISTORY ENDPOINT
# ═════════════════════════════════════════════════════════════════════════════

@app.get("/api/person/{person_id}/history")
async def get_person_history(person_id: str, limit: int = 20):
    """
    Retrieve all past session summaries for a given person_id.
    Returns [{date, summary, transcript}] sorted newest-first.
    """
    if sessions_collection is None:
        raise HTTPException(503, detail="Sessions database not connected")

    try:
        cursor = sessions_collection.find(
            {"person_id": person_id},
            {"_id": 0, "transcript": 1, "summary": 1, "date": 1, "person_name": 1},
        ).sort("date", -1).limit(limit)

        sessions = []
        for doc in cursor:
            sessions.append({
                "date":        doc["date"].isoformat() if doc.get("date") else "",
                "summary":     doc.get("summary", ""),
                "transcript":  doc.get("transcript", ""),
                "person_name": doc.get("person_name", person_id),
            })

        return _ok_response(sessions)

    except Exception as e:
        logger.error(f"get_person_history error: {e}", exc_info=True)
        raise HTTPException(500, detail=str(e))


# ═════════════════════════════════════════════════════════════════════════════
# ENTRY POINT (for direct execution — prefer run.py)
# ═════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main_api:app", host="0.0.0.0", port=8000, reload=True)
