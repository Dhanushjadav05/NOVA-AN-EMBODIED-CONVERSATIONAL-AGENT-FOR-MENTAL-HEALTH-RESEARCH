import sqlite3
import logging
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker
from app.config import settings

logger = logging.getLogger(__name__)

# SQLite requires check_same_thread=False for multi-threaded FastAPI handlers
connect_args = {"check_same_thread": False} if "sqlite" in settings.DATABASE_URL else {}

engine = create_engine(
    settings.DATABASE_URL,
    connect_args=connect_args
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

def migrate_database():
    """Ensure all required columns exist in SQLite database."""
    Base.metadata.create_all(bind=engine)
    
    if "sqlite" in settings.DATABASE_URL:
        db_path = settings.DATA_DIR / "avatar.db"
        if db_path.exists():
            try:
                conn = sqlite3.connect(str(db_path))
                cursor = conn.cursor()
                cursor.execute("PRAGMA table_info(conversation_turns)")
                columns = [row[1] for row in cursor.fetchall()]
                
                required_cols = {
                    "facial_expression": "TEXT DEFAULT 'neutral'",
                    "audio_analysis_json": "TEXT",
                    "nova_response_json": "TEXT",
                    "processing_time_ms": "REAL DEFAULT 0.0"
                }
                
                for col_name, col_type in required_cols.items():
                    if col_name not in columns:
                        logger.info(f"Adding missing column '{col_name}' to conversation_turns table...")
                        cursor.execute(f"ALTER TABLE conversation_turns ADD COLUMN {col_name} {col_type}")

                # Ensure status column in sessions table
                cursor.execute("PRAGMA table_info(sessions)")
                sess_columns = [row[1] for row in cursor.fetchall()]
                if "status" not in sess_columns:
                    logger.info("Adding missing column 'status' to sessions table...")
                    cursor.execute("ALTER TABLE sessions ADD COLUMN status TEXT DEFAULT 'created'")
                
                conn.commit()
                conn.close()
            except Exception as e:
                logger.warning(f"Database migration check error: {e}")

def get_db():
    """FastAPI Dependency for database session management."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
