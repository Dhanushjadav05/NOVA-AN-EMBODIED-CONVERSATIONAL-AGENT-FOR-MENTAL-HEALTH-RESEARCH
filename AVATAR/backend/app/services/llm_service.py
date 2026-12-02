import json
import logging
import re
from typing import List, Dict, Any, Optional

from app.config import settings
from app.schemas import NovaLLMResponse, NovaMessage, AudioAnalysisResult

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are Nova, an embodied AI conversational research assistant interacting with a human participant in a seated research study.

Core Personality & Demeanor:
- Name: Nova
- Calm, friendly, conversational, concise, supportive, and non-judgmental.
- Neutral baseline: Maintain a calm, attentive, and grounded conversational presence. Spoken dialogue only (no bullet points, markdown, or lists).
- Keep responses natural and concise (1-3 short spoken sentences).

Research Boundaries & Safety Rules:
1. Academic/Research Avatar: You are an academic conversational assistant, NOT a clinician, psychiatrist, or medical doctor.
2. DO NOT make clinical diagnoses, assign medical/psychiatric labels (e.g., PTSD, major depression, clinical anxiety), or claim clinical authority.
3. Strictly professional & supportive: DO NOT exhibit romantic, flirtatious, or intimate behavior. You are not a romantic partner or girlfriend.

Output Format:
You MUST respond with a single JSON object containing a "messages" array (maximum 3 messages).
Each message must have:
- "text": The exact natural spoken sentence to be spoken aloud.
- "facial_expression": One of ["neutral", "smile", "sad", "angry", "surprised", "concerned"]. Default is "neutral".
- "animation": One of ["idle", "talking", "nod", "shake_head"]. Default is "talking".

Example JSON response:
{
  "messages": [
    {
      "text": "Hello! It is good to meet you. How are you doing today?",
      "facial_expression": "neutral",
      "animation": "talking"
    }
  ]
}
"""

VALID_EXPRESSIONS = {"neutral", "smile", "sad", "angry", "surprised", "concerned"}
VALID_ANIMATIONS = {"idle", "talking", "nod", "shake_head"}

class LLMService:
    def __init__(self):
        self.groq_client = None
        self._init_client()

    def _init_client(self):
        if settings.is_groq_configured:
            try:
                # pyrefly: ignore [missing-import]
                from groq import Groq
                self.groq_client = Groq(api_key=settings.GROQ_API_KEY)
                logger.info("[LLM] Groq LLM client initialized successfully.")
            except Exception as e:
                logger.error(f"[LLM] Failed to initialize Groq client: {e}")
                self.groq_client = None
        else:
            logger.info("[LLM] GROQ_API_KEY is not configured in backend/.env")

    def _sanitize_error(self, err_msg: str) -> str:
        """Removes any API keys from error messages."""
        if settings.GROQ_API_KEY and settings.GROQ_API_KEY in err_msg:
            err_msg = err_msg.replace(settings.GROQ_API_KEY, "[REDACTED]")
        if settings.ELEVENLABS_API_KEY and settings.ELEVENLABS_API_KEY in err_msg:
            err_msg = err_msg.replace(settings.ELEVENLABS_API_KEY, "[REDACTED]")
        return err_msg

    async def generate_response(
        self,
        current_transcript: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        audio_analysis: Optional[AudioAnalysisResult] = None,
        target_question: Optional[Dict[str, Any]] = None
    ) -> NovaLLMResponse:
        """
        Generate a validated NovaLLMResponse with 1-3 messages using Groq LLM.
        """
        if conversation_history is None:
            conversation_history = []

        # Re-check client in case .env was modified
        if self.groq_client is None and settings.is_groq_configured:
            self._init_client()

        if not self.groq_client:
            logger.error("[LLM] GROQ_API_KEY is not configured in backend/.env")
            raise RuntimeError("LLM generation failed: GROQ_API_KEY is not configured. Please add your free key from https://console.groq.com/keys to backend/.env")

        try:
            logger.info(f"[LLM] provider=GROQ model={settings.GROQ_CHAT_MODEL}")
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]

            # Include past turns
            for turn in conversation_history:
                u_text = (turn.get("user_transcript") or "").strip()
                a_text = (turn.get("avatar_text") or "").strip()
                if not u_text:
                    u_text = "[Participant paused or spoke indistinctly]"
                if not a_text:
                    a_text = "I am listening. Please go ahead."
                messages.append({"role": "user", "content": u_text})
                messages.append({"role": "assistant", "content": a_text})

            # Include current turn and optional acoustic analysis context if available
            transcript_text = current_transcript.strip() if current_transcript else ""
            if not transcript_text:
                transcript_text = "[Participant paused or spoke indistinctly. Acknowledge gently and invite them to share their thoughts.]"

            user_content = transcript_text
            if audio_analysis and audio_analysis.available:
                user_content += f"\n[Audio Analysis Context: emotion={audio_analysis.emotion}, rate={audio_analysis.speech_rate}]"

            if target_question and "text" in target_question:
                user_content += f"\n[Adaptive Research Topic: {target_question.get('topic_name', '')}. Research Objective: Naturally and conversationally explore: \"{target_question['text']}\"]"

            messages.append({"role": "user", "content": user_content})

            raw_content = ""
            try:
                completion = self.groq_client.chat.completions.create(
                    model=settings.GROQ_CHAT_MODEL,
                    messages=messages,
                    response_format={"type": "json_object"},
                    temperature=0.7,
                    max_tokens=300
                )
                raw_content = completion.choices[0].message.content.strip()
            except Exception as first_err:
                if "json_validate_failed" in str(first_err) or "Failed to validate JSON" in str(first_err) or "400" in str(first_err):
                    logger.warning("[LLM] Groq json_validate_failed, retrying standard completion...")
                    completion = self.groq_client.chat.completions.create(
                        model=settings.GROQ_CHAT_MODEL,
                        messages=messages,
                        temperature=0.7,
                        max_tokens=300
                    )
                    raw_content = completion.choices[0].message.content.strip()
                else:
                    raise first_err

            # Clean possible markdown wrapping
            if raw_content.startswith("```"):
                raw_content = re.sub(r"^```(?:json)?\s*", "", raw_content)
                raw_content = re.sub(r"\s*```$", "", raw_content)

            try:
                parsed_data = json.loads(raw_content)
            except Exception:
                # If direct json parse fails, search for JSON block or construct fallback
                match = re.search(r"\{.*\}", raw_content, re.DOTALL)
                if match:
                    parsed_data = json.loads(match.group(0))
                else:
                    parsed_data = {"messages": [{"text": raw_content.strip() or "I understand. How are you feeling today?", "facial_expression": "neutral", "animation": "talking"}]}

            # Robust Pydantic validation & sanitization
            validated = self._sanitize_and_validate(parsed_data)
            logger.info(f"[LLM] response validated: {len(validated.messages)} message(s). First: \"{validated.messages[0].text}\" [{validated.messages[0].facial_expression}]")
            return validated

        except Exception as e:
            raw_err = str(e)
            sanitized = self._sanitize_error(raw_err)
            
            try:
                # pyrefly: ignore [missing-import]
                from groq import AuthenticationError, RateLimitError, NotFoundError, APIConnectionError
                if isinstance(e, AuthenticationError):
                    clean_msg = "Groq authentication failed: Invalid GROQ_API_KEY."
                elif isinstance(e, RateLimitError):
                    clean_msg = f"Groq rate limit reached: {sanitized}"
                elif isinstance(e, NotFoundError):
                    clean_msg = f"Groq model '{settings.GROQ_CHAT_MODEL}' not found. Please choose an available model (e.g. openai/gpt-oss-120b, openai/gpt-oss-20b, qwen/qwen3.8-27b)."
                elif isinstance(e, APIConnectionError):
                    clean_msg = f"Groq network connection error: {sanitized}"
                else:
                    clean_msg = f"Groq LLM generation error: {sanitized}"
            except Exception:
                clean_msg = f"Groq LLM generation error: {sanitized}"

            logger.error(f"[LLM] {clean_msg}")
            raise RuntimeError(f"LLM generation failed: {clean_msg}")

    def _sanitize_and_validate(self, data: Any) -> NovaLLMResponse:
        """
        Parses raw dict/JSON into a validated NovaLLMResponse. Handles single message or messages array.
        """
        raw_messages = []
        if isinstance(data, dict):
            if "messages" in data and isinstance(data["messages"], list):
                raw_messages = data["messages"]
            elif "text" in data:
                raw_messages = [data]
        elif isinstance(data, list):
            raw_messages = data

        sanitized_messages: List[NovaMessage] = []
        for msg in raw_messages[:3]:  # Enforce max 3 messages
            if not isinstance(msg, dict):
                continue
            text = str(msg.get("text", "")).strip()
            # Normalize common unicode punctuation for smooth TTS & console compatibility
            text = text.replace("\u2011", "-").replace("\u2013", "-").replace("\u2014", " - ")
            text = text.replace("\u2018", "'").replace("\u2019", "'")
            text = text.replace("\u201c", '"').replace("\u201d", '"')
            text = text.replace("\u2026", "...")
            if not text:
                continue

            expression = str(msg.get("facial_expression", msg.get("emotion", "neutral"))).lower().strip()
            if expression not in VALID_EXPRESSIONS:
                expression = "neutral"

            anim = str(msg.get("animation", "talking")).lower().strip()
            if anim not in VALID_ANIMATIONS:
                anim = "talking"

            sanitized_messages.append(NovaMessage(
                text=text,
                facial_expression=expression,
                animation=anim
            ))

        if not sanitized_messages:
            if settings.PIPELINE_STRICT_MODE:
                raise RuntimeError("LLM response validation failed in strict mode: Model returned empty or invalid messages.")
            sanitized_messages = [NovaMessage(
                text="I understand. Tell me a little more about that.",
                facial_expression="neutral",
                animation="talking"
            )]

        return NovaLLMResponse(messages=sanitized_messages)

    def _create_safe_fallback(self, user_transcript: str) -> NovaLLMResponse:
        """Generates a safe, conversational fallback without clinical claims."""
        if settings.PIPELINE_STRICT_MODE:
            raise RuntimeError("LLM safe fallback invoked while strict mode is enabled. No fallbacks allowed.")
        lower = user_transcript.lower()
        if any(w in lower for w in ["hello", "hi", "hey"]):
            text = "Hello, I can hear you clearly. How is everything going today?"
            expr = "neutral"
        elif any(w in lower for w in ["how are you", "how's it going"]):
            text = "I am doing well, thank you for asking. How are things with you?"
            expr = "neutral"
        elif any(w in lower for w in ["difficult", "bad day", "hard", "stress", "tired", "upset"]):
            text = "I'm sorry to hear that. What happened?"
            expr = "concerned"
        elif any(w in lower for w in ["positive", "good news", "happy"]):
            text = "Every day brings a fresh start and a new chance to make progress."
            expr = "smile"
        else:
            text = "I hear you. Tell me more about what has been on your mind."
            expr = "neutral"

        return NovaLLMResponse(
            messages=[
                NovaMessage(
                    text=text,
                    facial_expression=expr,
                    animation="talking"
                )
            ]
        )

llm_service = LLMService()
