import datetime
from sqlalchemy import Column, String, Integer, Float, DateTime, ForeignKey, Text
from sqlalchemy.orm import relationship
from app.database import Base

class Session(Base):
    __tablename__ = "sessions"

    id = Column(String(64), primary_key=True, index=True)
    research_id = Column(String(128), nullable=True, index=True)
    status = Column(String(32), default="created")
    created_at = Column(DateTime, default=lambda: datetime.datetime.now(datetime.timezone.utc))
    ended_at = Column(DateTime, nullable=True)
    metadata_json = Column(Text, nullable=True)

    turns = relationship("ConversationTurn", back_populates="session", cascade="all, delete-orphan")

class ConversationTurn(Base):
    __tablename__ = "conversation_turns"

    id = Column(String(64), primary_key=True, index=True)
    session_id = Column(String(64), ForeignKey("sessions.id"), nullable=False, index=True)
    turn_number = Column(Integer, nullable=False)
    timestamp = Column(DateTime, default=lambda: datetime.datetime.now(datetime.timezone.utc))
    
    user_transcript = Column(Text, nullable=False, default="")
    avatar_text = Column(Text, nullable=False, default="")
    facial_expression = Column(String(32), default="neutral")
    animation = Column(String(32), default="talking")
    
    audio_analysis_json = Column(Text, nullable=True)
    nova_response_json = Column(Text, nullable=True)
    
    user_audio_path = Column(String(255), nullable=True)
    avatar_audio_path = Column(String(255), nullable=True)
    lip_sync_path = Column(String(255), nullable=True)
    
    processing_status = Column(String(32), default="success")
    processing_time_seconds = Column(Float, default=0.0)
    processing_time_ms = Column(Float, default=0.0)

    session = relationship("Session", back_populates="turns")

class Participant(Base):
    __tablename__ = "participants"

    id = Column(String(128), primary_key=True, index=True)
    created_at = Column(DateTime, default=lambda: datetime.datetime.now(datetime.timezone.utc))
    notes = Column(Text, nullable=True)
    demographics_json = Column(Text, nullable=True)
