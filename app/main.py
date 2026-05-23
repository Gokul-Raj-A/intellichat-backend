from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel, field_validator
from sqlalchemy.orm import Session
from typing import List, Optional
import json
import models
from database import engine, Base, SessionLocal
from services.llm_service import stream_llm_response, get_llm_response, clear_session
from auth import (
    get_db, hash_password, verify_password,
    create_access_token, get_current_user, get_current_user_optional
)

Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="IntelliChat API",
    description="LLM-powered conversational AI — Llama 3.3 70B via Groq, streaming + JWT auth",
    version="4.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Schemas ───────────────────────────────────────────────────────────────────
class RegisterRequest(BaseModel):
    username: str
    email: str
    password: str

    @field_validator("username")
    @classmethod
    def username_valid(cls, v):
        v = v.strip()
        if len(v) < 3: raise ValueError("Username must be at least 3 characters")
        if len(v) > 30: raise ValueError("Username must be under 30 characters")
        return v

    @field_validator("password")
    @classmethod
    def password_valid(cls, v):
        if len(v) < 6: raise ValueError("Password must be at least 6 characters")
        return v

class TokenResponse(BaseModel):
    access_token: str
    token_type: str
    username: str
    email: str

class UserResponse(BaseModel):
    id: int
    username: str
    email: str
    created_at: str

class ChatRequest(BaseModel):
    session_id: str
    message: str

class ClearRequest(BaseModel):
    session_id: str

class HistoryItem(BaseModel):
    user_message: str
    bot_response: str
    created_at: str

class StatsResponse(BaseModel):
    total_sessions: int
    total_messages: int
    active_sessions: int

# ── Auth ──────────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {"status": "✅ IntelliChat API v4.0 running", "model": "llama-3.3-70b-versatile", "streaming": True}

@app.post("/auth/register", response_model=TokenResponse, status_code=201)
def register(req: RegisterRequest, db: Session = Depends(get_db)):
    if db.query(models.User).filter(models.User.username == req.username).first():
        raise HTTPException(status_code=409, detail="Username already taken")
    if db.query(models.User).filter(models.User.email == req.email).first():
        raise HTTPException(status_code=409, detail="Email already registered")
    user = models.User(username=req.username, email=req.email, hashed_password=hash_password(req.password))
    db.add(user); db.commit(); db.refresh(user)
    token = create_access_token({"sub": user.username})
    return TokenResponse(access_token=token, token_type="bearer", username=user.username, email=user.email)

@app.post("/auth/login", response_model=TokenResponse)
def login(form: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    user = db.query(models.User).filter(models.User.username == form.username).first()
    if not user or not verify_password(form.password, user.hashed_password):
        raise HTTPException(status_code=401, detail="Incorrect username or password")
    token = create_access_token({"sub": user.username})
    return TokenResponse(access_token=token, token_type="bearer", username=user.username, email=user.email)

@app.get("/auth/me", response_model=UserResponse)
def me(current_user: models.User = Depends(get_current_user)):
    return UserResponse(id=current_user.id, username=current_user.username,
                        email=current_user.email, created_at=str(current_user.created_at))

# ── Streaming chat ────────────────────────────────────────────────────────────
@app.post("/chat/stream")
def chat_stream(
    request: ChatRequest,
    db: Session = Depends(get_db),
    current_user: Optional[models.User] = Depends(get_current_user_optional)
):
    """
    Server-Sent Events endpoint.
    Streams response chunks as: data: <chunk>\n\n
    Sends data: [DONE]\n\n when complete.
    Saves full reply to DB after streaming.
    """
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")
    if len(request.message) > 2000:
        raise HTTPException(status_code=400, detail="Message too long.")

    def generate():
        full_reply = ""
        for chunk in stream_llm_response(request.session_id, request.message):
            full_reply += chunk
            # Escape newlines so SSE stays on one line per event
            safe = chunk.replace("\n", "\\n")
            yield f"data: {safe}\n\n"

        # Save to DB after full reply received
        try:
            chat_entry = models.Chat(
                session_id=request.session_id,
                user_message=request.message,
                bot_response=full_reply,
                user_id=current_user.id if current_user else None
            )
            db.add(chat_entry)
            db.commit()
        except Exception:
            pass

        yield "data: [DONE]\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

# ── Non-streaming fallback ────────────────────────────────────────────────────
@app.post("/chat")
def chat(
    request: ChatRequest,
    db: Session = Depends(get_db),
    current_user: Optional[models.User] = Depends(get_current_user_optional)
):
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")
    bot_reply = get_llm_response(request.session_id, request.message)
    chat_entry = models.Chat(session_id=request.session_id, user_message=request.message,
                              bot_response=bot_reply, user_id=current_user.id if current_user else None)
    db.add(chat_entry); db.commit()
    return {"reply": bot_reply, "session_id": request.session_id}

@app.post("/clear")
def clear_chat(request: ClearRequest, current_user: Optional[models.User] = Depends(get_current_user_optional)):
    clear_session(request.session_id)
    return {"status": "✅ Session memory cleared"}

@app.get("/history/{session_id}", response_model=List[HistoryItem])
def get_history(session_id: str, db: Session = Depends(get_db),
                current_user: models.User = Depends(get_current_user)):
    records = (db.query(models.Chat)
               .filter(models.Chat.session_id == session_id, models.Chat.user_id == current_user.id)
               .order_by(models.Chat.id.asc()).all())
    return [HistoryItem(user_message=r.user_message, bot_response=r.bot_response,
                        created_at=str(r.created_at)) for r in records]

@app.get("/sessions")
def list_sessions(db: Session = Depends(get_db), current_user: models.User = Depends(get_current_user)):
    results = (db.query(models.Chat.session_id)
               .filter(models.Chat.user_id == current_user.id).distinct().all())
    return {"sessions": [r.session_id for r in results]}

@app.get("/stats", response_model=StatsResponse)
def get_stats(db: Session = Depends(get_db), current_user: models.User = Depends(get_current_user)):
    from services.llm_service import session_conversations
    return StatsResponse(
        total_sessions=db.query(models.Chat.session_id).filter(models.Chat.user_id == current_user.id).distinct().count(),
        total_messages=db.query(models.Chat).filter(models.Chat.user_id == current_user.id).count(),
        active_sessions=len(session_conversations)
    )
