import os
import sys
import time
import uuid
import shutil
from dotenv import load_dotenv

# ── Project root ── anchor CWD so all relative paths work regardless of
# where uvicorn/gunicorn is launched from.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)

# Load environment at the very top
load_dotenv(os.path.join(BASE_DIR, ".env"))

from fastapi import FastAPI, Request, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware
from pydantic import BaseModel
from typing import Optional

# Core pipeline
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.gateway import LLMGateway
from src.pipeline.prediction_pipeline import PredictionPipeline

# Enterprise components
from src.components.memory import ConversationMemory
from src.components.guardrails import Guardrails, GuardrailViolation
from src.components.governance import GovernanceLayer
from src.components.security import SecurityLayer
from src.components.observability import ObservabilityLayer
from src.components.model_evaluator import ModelEvaluator

from src.exception import CustomException
from src.logger import logging

# ------------------------------------------------------------------
# App & Middleware
# ------------------------------------------------------------------
app = FastAPI(title="Custom RAG API")

SECRET_KEY = os.getenv("FLASK_SECRET_KEY", os.urandom(24).hex())
app.add_middleware(SessionMiddleware, secret_key=SECRET_KEY, max_age=86400)

# ------------------------------------------------------------------
# Static files & Templates
# ------------------------------------------------------------------
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))

# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------
UPLOAD_FOLDER = os.path.join(BASE_DIR, "data", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
MAX_UPLOAD_SIZE = 32 * 1024 * 1024  # 32 MB

# ------------------------------------------------------------------
# Lazy-Loaded Singletons
# ------------------------------------------------------------------
_gateway = None
_memory = None
_guardrails = None
_governance = None
_security = None
_observability = None
_prediction_pipeline = None
_evaluator = None


def get_gateway():
    global _gateway
    if _gateway is None:
        _gateway = LLMGateway()
    return _gateway


def get_memory():
    global _memory
    if _memory is None:
        _memory = ConversationMemory()
    return _memory


def get_guardrails():
    global _guardrails
    if _guardrails is None:
        _guardrails = Guardrails()
    return _guardrails


def get_governance():
    global _governance
    if _governance is None:
        _governance = GovernanceLayer()
    return _governance


def get_security():
    global _security
    if _security is None:
        _security = SecurityLayer()
    return _security


def get_observability():
    global _observability
    if _observability is None:
        _observability = ObservabilityLayer()
    return _observability


def get_prediction_pipeline():
    global _prediction_pipeline
    if _prediction_pipeline is None:
        _prediction_pipeline = PredictionPipeline(gateway=get_gateway())
    return _prediction_pipeline


def get_evaluator():
    global _evaluator
    if _evaluator is None:
        _evaluator = ModelEvaluator(gateway=get_gateway())
    return _evaluator


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() == "pdf"


def _get_session_id(request: Request) -> str:
    """Return (and persist) a stable session UUID."""
    sid = request.session.get("sid")
    if not sid:
        sid = str(uuid.uuid4())
        request.session["sid"] = sid
    return sid


# ------------------------------------------------------------------
# Request / Response schemas
# ------------------------------------------------------------------

class QueryRequest(BaseModel):
    query: str = ""
    api_key: Optional[str] = None


class ApiKeyVerifyRequest(BaseModel):
    api_key: str = ""


# ------------------------------------------------------------------
# Routes
# ------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request, "index.html")


@app.get("/health")
async def health():
    try:
        status = get_observability().health_check()
        http_code = 200 if status.get("overall") == "healthy" else 207
        return JSONResponse(content=status, status_code=http_code)
    except Exception as e:
        return JSONResponse(content={"overall": "error", "detail": str(e)}, status_code=500)


@app.get("/api/key-status")
async def get_key_status(request: Request):
    """Check the current API key status (custom in session vs system default)."""
    custom_key = request.session.get("custom_groq_api_key", "").strip()
    env_key = os.getenv("GROQ_API_KEY", "").strip().strip('"').strip("'")
    
    if custom_key:
        preview = f"{custom_key[:4]}...{custom_key[-4:]}" if len(custom_key) >= 8 else "***"
        return {
            "status": "custom",
            "has_key": True,
            "is_custom": True,
            "preview": preview,
            "message": "Custom user Groq API key is active."
        }
    elif env_key:
        preview = f"{env_key[:4]}...{env_key[-4:]}" if len(env_key) >= 8 else "***"
        return {
            "status": "default",
            "has_key": True,
            "is_custom": False,
            "preview": preview,
            "message": "Using server default Groq API key."
        }
    else:
        return {
            "status": "missing",
            "has_key": False,
            "is_custom": False,
            "preview": None,
            "message": "No Groq API key found. Please provide an API key."
        }


@app.post("/api/verify-key")
async def verify_api_key(request: Request, body: ApiKeyVerifyRequest):
    """Validate a user-provided Groq API key and save it to session upon success."""
    raw_key = (body.api_key or "").strip().strip('"').strip("'")
    if not raw_key:
        return JSONResponse(
            content={"success": False, "error": "API Key is empty. Please enter your Groq API key."},
            status_code=400
        )
    
    is_valid, message = LLMGateway.validate_api_key(raw_key)
    if is_valid:
        request.session["custom_groq_api_key"] = raw_key
        preview = f"{raw_key[:4]}...{raw_key[-4:]}" if len(raw_key) >= 8 else "***"
        logging.info(f"Custom Groq API key verified and stored in session ({preview}).")
        return {
            "success": True,
            "message": message,
            "preview": preview
        }
    else:
        logging.warning(f"Groq API key verification failed: {message}")
        return JSONResponse(
            content={"success": False, "error": message},
            status_code=400
        )


@app.post("/api/clear-key")
async def clear_api_key(request: Request):
    """Remove user's custom API key from session, reverting to server default if available."""
    request.session.pop("custom_groq_api_key", None)
    env_key = os.getenv("GROQ_API_KEY", "").strip()
    return {
        "success": True,
        "message": "Custom API key removed. Reverted to server default." if env_key else "Custom API key removed.",
        "has_default_key": bool(env_key)
    }


@app.post("/upload")
async def upload_file(request: Request, file: UploadFile = File(...)):
    try:
        session_id = _get_session_id(request)
        # Clear previous chat memory for this session when uploading a new document
        get_memory().clear(session_id)

        if not file.filename:
            raise HTTPException(status_code=400, detail="No selected file")

        if not allowed_file(file.filename):
            raise HTTPException(status_code=400, detail="Only PDF files are allowed.")

        # Guard against oversized uploads
        contents = await file.read()
        if len(contents) > MAX_UPLOAD_SIZE:
            raise HTTPException(status_code=413, detail="File too large. Maximum size is 32 MB.")

        # Sanitise filename (replicate werkzeug.secure_filename behaviour)
        safe_name = os.path.basename(file.filename).replace(" ", "_")
        file_path = os.path.join(UPLOAD_FOLDER, safe_name)

        with open(file_path, "wb") as f:
            f.write(contents)

        logging.info(f"File saved to {file_path}. Starting ingestion…")

        ingestion = DataIngestion()
        chunks = ingestion.initiate_data_ingestion(file_path)

        if not chunks:
            return JSONResponse(
                content={"error": "No text could be extracted from the PDF. It might be scanned or empty."},
                status_code=400,
            )

        transformation = DataTransformation()
        transformation.initiate_data_transformation(chunks, clear_existing=True)

        return {"success": f"File '{safe_name}' uploaded and indexed successfully!"}

    except HTTPException:
        raise
    except Exception as e:
        import traceback as _tb
        logging.error(f"Error in upload_file: {e}\n{_tb.format_exc()}")
        return JSONResponse(content={"error": str(e)}, status_code=500)


@app.post("/query")
async def get_answer(request: Request, body: QueryRequest):
    session_id = _get_session_id(request)
    hashed_sid = get_security().hash_session_id(session_id)
    start = time.time()
    raw_query = body.query
    error_str = None

    # Resolve active API key: request body -> header -> session -> environment
    custom_key = (
        (body.api_key or "").strip()
        or request.headers.get("x-groq-api-key", "").strip()
        or request.session.get("custom_groq_api_key", "").strip()
        or os.getenv("GROQ_API_KEY", "").strip().strip('"').strip("'")
    )

    if not custom_key:
        return JSONResponse(
            content={"error": "No API Key found. Please enter your LLM API key in the configuration bar above to ask questions."},
            status_code=400,
        )

    # Build active gateway for this key
    active_gateway = LLMGateway(api_key=custom_key)

    try:
        # ── 1. Security ───────────────────────────────────────────────
        clean_query = get_security().sanitise_input(raw_query)
        ok, sec_reason = get_security().scan_for_injection(clean_query)
        if not ok:
            logging.warning(f"Security block [{hashed_sid}]: {sec_reason}")
            return JSONResponse(
                content=get_security().get_blocked_response(sec_reason),
                status_code=400,
            )

        # ── 2. Memory ─────────────────────────────────────────────────
        chat_history = get_memory().get_history(session_id)

        # ── 3. Guardrails ─────────────────────────────────────────────
        try:
            safe_query = get_guardrails().check_input(clean_query)
        except GuardrailViolation as gv:
            logging.warning(f"Guardrail input block [{hashed_sid}]: {gv}")
            return JSONResponse(
                content=get_guardrails().get_violation_response(str(gv)),
                status_code=400,
            )

        # ── 4. Prediction pipeline ─────────────────────────────────────
        result = get_prediction_pipeline().predict(
            safe_query, chat_history=chat_history, gateway=active_gateway
        )
        raw_answer = result.get("answer", "")
        sources    = result.get("sources", [])
        meta       = result.get("_meta", {})

        # ── 5. Guardrails Output ──────────────────────────────────────
        safe_answer = get_guardrails().check_output(raw_answer)

        # ── 6. Governance ─────────────────────────────────────────────
        policy_passed, policy_reason = get_governance().enforce_policy(
            safe_query, safe_answer, sources
        )
        get_governance().audit_log({
            "session_id": hashed_sid,
            "query": safe_query,
            "answer": safe_answer,
            "num_sources": len(sources),
            "policy_passed": policy_passed,
            "policy_reason": policy_reason,
        })

        # ── 7. Evaluation ─────────────────────────────────────────────
        context_text = "\n\n".join([s.get("content", "") for s in sources])
        eval_scores = {}
        if sources:
            try:
                eval_scores = get_evaluator().evaluate_single(
                    safe_query, safe_answer, context_text, gateway=active_gateway
                )
            except Exception as ee:
                logging.warning(f"Live LLM evaluation scoring failed: {ee}")

        # ── 8. Observability ──────────────────────────────────────────
        latency = time.time() - start
        get_observability().record_request(
            session_id=hashed_sid,
            query=safe_query,
            answer=safe_answer,
            latency=latency,
            num_docs=meta.get("num_docs", len(sources)),
            avg_score=meta.get("avg_score", 0.0),
            eval_scores=eval_scores,
        )

        # ── 9. Memory Storage ─────────────────────────────────────────
        get_memory().add_turn(session_id, "user",      safe_query)
        get_memory().add_turn(session_id, "assistant", safe_answer)

        return {"answer": safe_answer, "sources": sources}

    except ValueError as ve:
        error_str = str(ve)
        latency = time.time() - start
        get_observability().record_request(
            session_id=hashed_sid,
            query=raw_query,
            answer="",
            latency=latency,
            error=error_str,
        )
        logging.warning(f"Validation error in get_answer [{hashed_sid}]: {error_str}")
        return JSONResponse(content={"error": error_str}, status_code=400)

    except Exception as e:
        error_str = str(e)
        err_lower = error_str.lower()
        if "401" in error_str or "invalid_api_key" in err_lower or "authenticationerror" in err_lower or "invalid api key" in err_lower:
            error_str = "Invalid API Key: The key was rejected (401 Unauthorized). Please check or update your key in the settings above."
            status_code = 400
        else:
            status_code = 500

        latency = time.time() - start
        get_observability().record_request(
            session_id=hashed_sid,
            query=raw_query,
            answer="",
            latency=latency,
            error=error_str,
        )
        logging.error(f"Error in get_answer [{hashed_sid}]: {e}")
        return JSONResponse(content={"error": error_str}, status_code=status_code)


@app.post("/reset")
async def reset_database(request: Request):
    try:
        session_id = _get_session_id(request)
        get_memory().clear(session_id)

        persist_directory = os.path.join(BASE_DIR, "data", "vector_store")
        if os.path.exists(persist_directory):
            shutil.rmtree(persist_directory)
            logging.info("Vector store deleted successfully.")
            return {"success": "Database cleared successfully! You can now upload fresh documents."}
        else:
            return {"success": "Database was already empty."}

    except Exception as e:
        logging.error(f"Error in reset_database: {e}")
        return JSONResponse(
            content={"error": f"Could not reset database: {str(e)}. It might be in use."},
            status_code=500,
        )


@app.get("/metrics")
async def metrics_summary():
    try:
        summary = get_observability().get_summary(n=100)
        return summary
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    host = os.environ.get("HOST", "127.0.0.1")   # use 0.0.0.0 in production (Docker/Render)
    port = int(os.environ.get("PORT", 10000))
    uvicorn.run("app:app", host=host, port=port, reload=False)