"""
In-memory session manager using cookies
No external dependencies required - perfect for development and small-scale production
"""

import uuid
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import threading


class MemorySessionManager:
    """
    Thread-safe in-memory session manager
    Stores conversation history and metadata for each session
    """

    def __init__(self, session_ttl_seconds: int = 3600):
        """
        Initialize the session manager

        Args:
            session_ttl_seconds: Time-to-live for sessions in seconds (default: 1 hour)
        """
        self.sessions: Dict[str, Dict] = {}
        self.session_ttl = timedelta(seconds=session_ttl_seconds)
        self.lock = threading.Lock()

    def create_session(self, user_metadata: Optional[Dict] = None) -> str:
        """
        Create a new session and return the session ID

        Args:
            user_metadata: Optional metadata to store with the session

        Returns:
            str: The generated session ID (UUID)
        """
        session_id = str(uuid.uuid4())

        with self.lock:
            self.sessions[session_id] = {
                "session_id": session_id,
                "created_at": datetime.now().isoformat(),
                "last_accessed": datetime.now().isoformat(),
                "expires_at": (datetime.now() + self.session_ttl).isoformat(),
                "conversation_history": [],
                "metadata": user_metadata or {},
                "message_count": 0,
            }

        return session_id

    def session_exists(self, session_id: str) -> bool:
        """Check if a session exists and is not expired"""
        with self.lock:
            if session_id not in self.sessions:
                return False

            # Check if expired
            expires_at = datetime.fromisoformat(self.sessions[session_id]["expires_at"])
            if datetime.now() > expires_at:
                # Clean up expired session
                del self.sessions[session_id]
                return False

            return True

    def add_message(
        self, session_id: str, role: str, content: str, metadata: Optional[Dict] = None
    ) -> bool:
        """
        Add a message to the session's conversation history

        Args:
            session_id: The session ID
            role: Message role ('user' or 'assistant')
            content: Message content
            metadata: Optional metadata for the message

        Returns:
            bool: True if successful, False if session doesn't exist
        """
        if not self.session_exists(session_id):
            return False

        with self.lock:
            message = {
                "role": role,
                "content": content,
                "timestamp": datetime.now().isoformat(),
                "metadata": metadata or {},
            }

            self.sessions[session_id]["conversation_history"].append(message)
            self.sessions[session_id]["message_count"] += 1
            self.sessions[session_id]["last_accessed"] = datetime.now().isoformat()

            # Extend TTL
            self.sessions[session_id]["expires_at"] = (
                datetime.now() + self.session_ttl
            ).isoformat()

        return True

    def get_conversation_history(self, session_id: str) -> Optional[List[Dict]]:
        """
        Get the conversation history for a session

        Args:
            session_id: The session ID

        Returns:
            List of message dictionaries, or None if session doesn't exist
        """
        if not self.session_exists(session_id):
            return None

        with self.lock:
            self.sessions[session_id]["last_accessed"] = datetime.now().isoformat()
            return self.sessions[session_id]["conversation_history"].copy()

    def get_session_metadata(self, session_id: str) -> Optional[Dict]:
        """Get session metadata"""
        if not self.session_exists(session_id):
            return None

        with self.lock:
            session = self.sessions[session_id]
            return {
                "session_id": session["session_id"],
                "created_at": session["created_at"],
                "last_accessed": session["last_accessed"],
                "expires_at": session["expires_at"],
                "message_count": session["message_count"],
                "metadata": session["metadata"],
            }

    def delete_session(self, session_id: str) -> bool:
        """Delete a session"""
        with self.lock:
            if session_id in self.sessions:
                del self.sessions[session_id]
                return True
            return False

    def cleanup_expired_sessions(self) -> int:
        """Remove expired sessions and return count of removed sessions"""
        with self.lock:
            expired = []

            for session_id, session in self.sessions.items():
                expires_at = datetime.fromisoformat(session["expires_at"])
                if datetime.now() > expires_at:
                    expired.append(session_id)

            for session_id in expired:
                del self.sessions[session_id]

            return len(expired)

    def get_stats(self) -> Dict:
        """Get statistics about the session manager"""
        with self.lock:
            total_messages = sum(
                session["message_count"] for session in self.sessions.values()
            )

            return {
                "active_sessions": len(self.sessions),
                "total_messages": total_messages,
                "average_messages_per_session": (
                    total_messages / len(self.sessions) if self.sessions else 0
                ),
            }


# Global instance
_session_manager: Optional[MemorySessionManager] = None


def get_session_manager(session_ttl_seconds: int = 3600) -> MemorySessionManager:
    """Get or create the global session manager instance"""
    global _session_manager

    if _session_manager is None:
        _session_manager = MemorySessionManager(session_ttl_seconds)

    return _session_manager
