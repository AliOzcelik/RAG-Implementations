from datetime import datetime, timezone

from sqlalchemy import create_engine, event, ForeignKey, JSON, DateTime, String, Text, TypeDecorator
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker


engine = create_engine("sqlite:///chats.db", connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


# SQLite ignores ON DELETE CASCADE unless foreign keys are enabled per connection.
@event.listens_for(engine, "connect")
def enable_foreign_keys(dbapi_connection, connection_record):
    dbapi_connection.execute("PRAGMA foreign_keys=ON")


class Base(DeclarativeBase):
    pass


def now_utc():
    return datetime.now(timezone.utc)


class UTCDateTime(TypeDecorator):
    """SQLite drops tzinfo on write, so normalise to UTC going in and
    re-attach it coming out."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value, dialect):
        if value is not None and value.tzinfo is not None:
            value = value.astimezone(timezone.utc)
        return value

    def process_result_value(self, value, dialect):
        if value is not None and value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value


class Chat(Base):
    __tablename__ = "chats"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    title: Mapped[str] = mapped_column(String, default="New chat")
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=now_utc)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime, default=now_utc, onupdate=now_utc)
    messages: Mapped[list["Message"]] = relationship(back_populates="chat", cascade="all, delete-orphan", order_by="Message.id")


class Message(Base):
    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(primary_key=True)
    chat_id: Mapped[str] = mapped_column(ForeignKey("chats.id", ondelete="CASCADE"), index=True)
    role: Mapped[str] = mapped_column(String)
    content: Mapped[str] = mapped_column(Text)
    route: Mapped[str | None] = mapped_column(String, nullable=True)
    sources: Mapped[list[dict] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=now_utc)
    chat: Mapped["Chat"] = relationship(back_populates="messages")
    
    
def init_db():
    Base.metadata.create_all(bind=engine)
    
def ensure_chat(db, chat_id, title):
    if db.get(Chat, chat_id) is None:
        chat = Chat(id=chat_id, title=title)
        db.add(chat)
        db.commit()
        db.refresh(chat)
    
        
def add_message(db, chat_id, role, content, route=None, sources=None):
    message = Message(chat_id=chat_id, role=role, content=content, route=route, sources=sources)
    db.add(message)
    chat = db.get(Chat, chat_id)
    if chat:
        chat.updated_at = now_utc()
    db.commit()
    
    
def list_chats(db):
    return db.query(Chat).order_by(Chat.updated_at.desc()).all()

def get_messages(db, chat_id):
    return db.query(Message).filter_by(chat_id=chat_id).order_by(Message.id).all()

def delete_chat(db, chat_id):
    chat = db.get(Chat, chat_id)
    if chat:
        db.delete(chat)        # cascade deletes its messages (relationship cascade)
        db.commit()