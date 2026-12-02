import datetime
from typing import Optional, List, Dict, Any
# pyrefly: ignore [missing-import]
from pydantic import BaseModel, Field, ConfigDict

class SessionStartRequest(BaseModel):
    research_id: Optional[str] = Field(default=None, description="Optional research/study participant identifier")
    metadata: Optional[Dict[str, Any]] = Field(default=None, description="Arbitrary session metadata")

class SessionEndRequest(BaseModel):
    session_id: str
    metadata: Optional[Dict[str, Any]] = Field(default=None, description="Optional closing session metadata")

class SessionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    session_id: str
    research_id: Optional[str] = None
    status: str = "created"
    created_at: datetime.datetime
    ended_at: Optional[datetime.datetime] = None
    total_turns: int = 0

class SessionEndResponse(BaseModel):
    session_id: str
    research_id: Optional[str] = None
    created_at: datetime.datetime
    ended_at: datetime.datetime
    duration_seconds: float
    total_turns: int
    report_url: str
    report_path: str
    status: str = "finalized"

class AudioAnalysisResult(BaseModel):
    stuttering: bool = False
    fumbles: List[str] = Field(default_factory=list)
    speech_rate: Optional[float] = None
    emotion: str = "neutral"
    confidence: float = 0.0
    available: bool = False
    note: Optional[str] = None

class NovaMessage(BaseModel):
    text: str
    facial_expression: str = Field(default="neutral", description="Expression: neutral, smile, sad, angry, surprised, concerned")
    animation: str = Field(default="talking", description="Animation: idle, talking, nod, shake_head")
    audio_url: Optional[str] = None
    lip_sync_url: Optional[str] = None

class NovaLLMResponse(BaseModel):
    messages: List[NovaMessage] = Field(..., max_length=3, description="List of 1-3 structured response messages")

class ChatAudioResponse(BaseModel):
    session_id: str
    turn_id: str
    turn_number: int
    user_transcript: str
    transcript: Optional[str] = None
    input_source: Optional[str] = "speech"
    asr_source: Optional[str] = "whisper"
    audio_analysis: Optional[Any] = None
    messages: List[NovaMessage]
    response: NovaMessage  # Primary/first message convenience field for client consumption
    next_action: Optional[Dict[str, Any]] = None
    acoustic_details: Optional[Dict[str, Any]] = None
    face_details: Optional[Dict[str, Any]] = None
    gaze_details: Optional[Dict[str, Any]] = None
    biomarkers: Optional[Dict[str, Any]] = None
    fusion_output: Optional[Dict[str, Any]] = None
    unimodal_predictions: Optional[List[Dict[str, Any]]] = None
    processing_time_seconds: float = 0.0
    providers_used: Optional[Dict[str, Any]] = None

    model_config = ConfigDict(extra="allow")

class TurnDetailResponse(BaseModel):
    turn_id: str
    session_id: str
    turn_number: int
    timestamp: datetime.datetime
    user_transcript: str
    audio_analysis: Optional[Dict[str, Any]] = None
    messages: Optional[List[Dict[str, Any]]] = None
    avatar_text: str
    facial_expression: str
    animation: str
    user_audio_url: Optional[str] = None
    avatar_audio_url: Optional[str] = None
    lip_sync_url: Optional[str] = None
    processing_status: str
    processing_time_seconds: float
    providers_used: Optional[Dict[str, Any]] = None

    model_config = ConfigDict(from_attributes=True)

class SessionTurnsResponse(BaseModel):
    session_id: str
    research_id: Optional[str] = None
    turns: List[TurnDetailResponse]

class HealthProvidersDetail(BaseModel):
    groq: bool = False
    edge_tts: bool = True
    elevenlabs: bool = False
    audio_model: bool = False
    face_model: bool = False
    gaze_model: bool = False
    fusion_transformer: bool = False
    rl_policy: bool = False

class HealthResponse(BaseModel):
    status: str = "healthy"
    version: str = "1.0.0"
    providers: HealthProvidersDetail
    database: str = "sqlite"

class ProviderHealthResponse(BaseModel):
    status: str = "ok"
    groq_configured: bool = False
    groq_stt_configured: bool = False
    groq_chat_configured: bool = False
    groq_chat_model: str = ""
    groq_stt_model: str = ""
    tts_provider: str = "edge-tts"
    edge_tts_configured: bool = True
    edge_tts_voice: str = "en-US-AvaNeural"
    elevenlabs_configured: bool = False
    elevenlabs_voice_configured: bool = False
    elevenlabs_model: str = ""
    fallback_audio_present: bool = False
    audio_model_loaded: bool = False
    face_model_loaded: bool = False
    gaze_model_loaded: bool = False
    fusion_transformer_loaded: bool = False
    rl_policy_loaded: bool = False
    database: str = "sqlite"
