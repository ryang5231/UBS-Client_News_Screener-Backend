"""
Test suite for apps/common/memory_session.py
Tests in-memory session management with cookies
"""

import time
from datetime import datetime, timedelta


from apps.common.memory_session import MemorySessionManager, get_session_manager


class TestMemorySessionManagerInit:
    """Tests for MemorySessionManager initialization"""

    def test_manager_init_default_ttl(self):
        """Test manager initializes with default 1-hour TTL"""
        manager = MemorySessionManager()
        assert manager.session_ttl == timedelta(seconds=3600)

    def test_manager_init_custom_ttl(self):
        """Test manager initializes with custom TTL"""
        manager = MemorySessionManager(session_ttl_seconds=1800)
        assert manager.session_ttl == timedelta(seconds=1800)

    def test_manager_init_empty_sessions(self):
        """Test manager starts with no sessions"""
        manager = MemorySessionManager()
        assert len(manager.sessions) == 0

    def test_manager_has_lock(self):
        """Test manager has threading lock"""
        manager = MemorySessionManager()
        assert hasattr(manager, "lock")
        assert manager.lock is not None


class TestCreateSession:
    """Tests for create_session() method"""

    def test_create_session_returns_uuid(self):
        """Test that create_session returns a valid UUID string"""
        manager = MemorySessionManager()
        session_id = manager.create_session()

        assert isinstance(session_id, str)
        assert (
            len(session_id) == 36
        )  # UUID format: xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
        assert session_id.count("-") == 4

    def test_create_session_stores_in_sessions_dict(self):
        """Test that session is stored in sessions dictionary"""
        manager = MemorySessionManager()
        session_id = manager.create_session()

        assert session_id in manager.sessions
        assert manager.sessions[session_id]["session_id"] == session_id

    def test_create_session_with_metadata(self):
        """Test creating session with custom metadata"""
        manager = MemorySessionManager()
        metadata = {"user_id": "12345", "source": "web"}
        session_id = manager.create_session(user_metadata=metadata)

        session = manager.sessions[session_id]
        assert session["metadata"] == metadata

    def test_create_session_without_metadata(self):
        """Test creating session without metadata defaults to empty dict"""
        manager = MemorySessionManager()
        session_id = manager.create_session()

        session = manager.sessions[session_id]
        assert session["metadata"] == {}

    def test_create_session_sets_timestamps(self):
        """Test that session has correct timestamp fields"""
        manager = MemorySessionManager()
        before = datetime.now()
        session_id = manager.create_session()
        after = datetime.now()

        session = manager.sessions[session_id]

        created_at = datetime.fromisoformat(session["created_at"])
        last_accessed = datetime.fromisoformat(session["last_accessed"])
        expires_at = datetime.fromisoformat(session["expires_at"])

        assert before <= created_at <= after
        assert before <= last_accessed <= after
        assert expires_at > created_at

    def test_create_session_sets_expiry_correctly(self):
        """Test that session expiry is set correctly based on TTL"""
        ttl_seconds = 1800  # 30 minutes
        manager = MemorySessionManager(session_ttl_seconds=ttl_seconds)

        before_expiry = datetime.now() + timedelta(seconds=ttl_seconds)
        session_id = manager.create_session()
        after_expiry = datetime.now() + timedelta(seconds=ttl_seconds)

        session = manager.sessions[session_id]
        expires_at = datetime.fromisoformat(session["expires_at"])

        assert before_expiry <= expires_at <= after_expiry

    def test_create_session_initializes_empty_history(self):
        """Test that new session has empty conversation history"""
        manager = MemorySessionManager()
        session_id = manager.create_session()

        session = manager.sessions[session_id]
        assert session["conversation_history"] == []
        assert session["message_count"] == 0

    def test_create_multiple_sessions_unique_ids(self):
        """Test that multiple sessions have unique IDs"""
        manager = MemorySessionManager()
        session_ids = [manager.create_session() for _ in range(10)]

        assert len(session_ids) == len(set(session_ids))  # All unique


class TestSessionExists:
    """Tests for session_exists() method"""

    def test_session_exists_returns_true_for_valid_session(self):
        """Test that session_exists returns True for existing session"""
        manager = MemorySessionManager()
        session_id = manager.create_session()

        assert manager.session_exists(session_id) is True

    def test_session_exists_returns_false_for_invalid_session(self):
        """Test that session_exists returns False for non-existent session"""
        manager = MemorySessionManager()
        fake_id = "00000000-0000-0000-0000-000000000000"

        assert manager.session_exists(fake_id) is False

    def test_session_exists_removes_expired_session(self):
        """Test that expired sessions are removed when checked"""
        manager = MemorySessionManager(session_ttl_seconds=1)
        session_id = manager.create_session()

        # Wait for expiry
        time.sleep(1.1)

        # Check should return False and remove session
        assert manager.session_exists(session_id) is False
        assert session_id not in manager.sessions

    def test_session_exists_keeps_non_expired_session(self):
        """Test that non-expired sessions remain in storage"""
        manager = MemorySessionManager(session_ttl_seconds=3600)
        session_id = manager.create_session()

        assert manager.session_exists(session_id) is True
        assert session_id in manager.sessions


class TestAddMessage:
    """Tests for add_message() method"""

    def test_add_message_to_valid_session(self):
        """Test adding message to existing session"""
        manager = MemorySessionManager()
        session_id = manager.create_session()

        result = manager.add_message(session_id, "user", "Hello!", {})
        assert result is True

    def test_add_message_to_invalid_session(self):
        """Test adding message to non-existent session returns False"""
        manager = MemorySessionManager()
        fake_id = "00000000-0000-0000-0000-000000000000"

        result = manager.add_message(fake_id, "user", "Hello!", {})
        assert result is False

    def test_add_message_stores_in_history(self):
        """Test that message is stored in conversation history"""
        manager = MemorySessionManager()
        session_id = manager.create_session()

        manager.add_message(session_id, "user", "Hello!", {})

        session = manager.sessions[session_id]
        assert len(session["conversation_history"]) == 1
        assert session["conversation_history"][0]["role"] == "user"
        assert session["conversation_history"][0]["content"] == "Hello!"

    def test_add_message_increments_count(self):
        """Test that message count is incremented"""
        manager = MemorySessionManager()
        session_id = manager.create_session()

        manager.add_message(session_id, "user", "Hello!")
        manager.add_message(session_id, "assistant", "Hi there!")

        session = manager.sessions[session_id]
        assert session["message_count"] == 2

    def test_add_message_with_metadata(self):
        """Test adding message with metadata"""
        manager = MemorySessionManager()
        session_id = manager.create_session()

        metadata = {"intent": "greeting", "confidence": 0.95}
        manager.add_message(session_id, "user", "Hello!", metadata)

        session = manager.sessions[session_id]
        message = session["conversation_history"][0]
        assert message["metadata"] == metadata

    def test_add_message_without_metadata(self):
        """Test adding message without metadata defaults to empty dict"""
        manager = MemorySessionManager()
        session_id = manager.create_session()

        manager.add_message(session_id, "user", "Hello!")

        session = manager.sessions[session_id]
        message = session["conversation_history"][0]
        assert message["metadata"] == {}

    def test_add_message_updates_last_accessed(self):
        """Test that adding message updates last_accessed timestamp"""
        manager = MemorySessionManager()
        session_id = manager.create_session()

        old_last_accessed = manager.sessions[session_id]["last_accessed"]
        time.sleep(0.1)
        manager.add_message(session_id, "user", "Hello!")

        new_last_accessed = manager.sessions[session_id]["last_accessed"]
        assert new_last_accessed > old_last_accessed

    def test_add_message_extends_ttl(self):
        """Test that adding message extends session TTL"""
        manager = MemorySessionManager(session_ttl_seconds=3600)
        session_id = manager.create_session()

        old_expiry = manager.sessions[session_id]["expires_at"]
        time.sleep(0.1)
        manager.add_message(session_id, "user", "Hello!")

        new_expiry = manager.sessions[session_id]["expires_at"]
        assert new_expiry > old_expiry

    def test_add_message_preserves_order(self):
        """Test that messages are stored in order"""
        manager = MemorySessionManager()
        session_id = manager.create_session()

        messages = ["First", "Second", "Third"]
        for msg in messages:
            manager.add_message(session_id, "user", msg)

        history = manager.sessions[session_id]["conversation_history"]
        stored_messages = [m["content"] for m in history]
        assert stored_messages == messages

    def test_add_message_includes_timestamp(self):
        """Test that message includes timestamp"""
        manager = MemorySessionManager()
        session_id = manager.create_session()

        before = datetime.now()
        manager.add_message(session_id, "user", "Hello!")
        after = datetime.now()

        message = manager.sessions[session_id]["conversation_history"][0]
        timestamp = datetime.fromisoformat(message["timestamp"])

        assert before <= timestamp <= after


class TestGetConversationHistory:
    """Tests for get_conversation_history() method"""

    def test_get_conversation_history_valid_session(self):
        """Test getting history from existing session"""
        manager = MemorySessionManager()
        session_id = manager.create_session()

        manager.add_message(session_id, "user", "Hello!")
        manager.add_message(session_id, "assistant", "Hi there!")

        history = manager.get_conversation_history(session_id)

        assert history is not None
        assert len(history) == 2
        assert history[0]["role"] == "user"
        assert history[1]["role"] == "assistant"

    def test_get_conversation_history_invalid_session(self):
        """Test getting history from non-existent session returns None"""
        manager = MemorySessionManager()
        fake_id = "00000000-0000-0000-0000-000000000000"

        history = manager.get_conversation_history(fake_id)
        assert history is None

    def test_get_conversation_history_returns_copy(self):
        """Test that returned history is a copy, not reference"""
        manager = MemorySessionManager()
        session_id = manager.create_session()

        manager.add_message(session_id, "user", "Hello!")

        history1 = manager.get_conversation_history(session_id)
        history2 = manager.get_conversation_history(session_id)

        # Modifying one shouldn't affect the other
        history1.append({"role": "user", "content": "Modified"})

        assert len(history2) == 1  # Still original length
        assert len(manager.sessions[session_id]["conversation_history"]) == 1

    def test_get_conversation_history_updates_last_accessed(self):
        """Test that getting history updates last_accessed"""
        manager = MemorySessionManager()
        session_id = manager.create_session()

        old_last_accessed = manager.sessions[session_id]["last_accessed"]
        time.sleep(0.1)
        manager.get_conversation_history(session_id)

        new_last_accessed = manager.sessions[session_id]["last_accessed"]
        assert new_last_accessed > old_last_accessed

    def test_get_conversation_history_empty_session(self):
        """Test getting history from session with no messages"""
        manager = MemorySessionManager()
        session_id = manager.create_session()

        history = manager.get_conversation_history(session_id)
        assert history == []


class TestGetSessionMetadata:
    """Tests for get_session_metadata() method"""

    def test_get_session_metadata_valid_session(self):
        """Test getting metadata from existing session"""
        manager = MemorySessionManager()
        user_meta = {"user_id": "123"}
        session_id = manager.create_session(user_metadata=user_meta)

        metadata = manager.get_session_metadata(session_id)

        assert metadata is not None
        assert metadata["session_id"] == session_id
        assert "created_at" in metadata
        assert "last_accessed" in metadata
        assert "expires_at" in metadata
        assert metadata["message_count"] == 0
        assert metadata["metadata"] == user_meta

    def test_get_session_metadata_invalid_session(self):
        """Test getting metadata from non-existent session returns None"""
        manager = MemorySessionManager()
        fake_id = "00000000-0000-0000-0000-000000000000"

        metadata = manager.get_session_metadata(fake_id)
        assert metadata is None

    def test_get_session_metadata_after_messages(self):
        """Test that metadata reflects message count"""
        manager = MemorySessionManager()
        session_id = manager.create_session()

        manager.add_message(session_id, "user", "Hello!")
        manager.add_message(session_id, "assistant", "Hi!")

        metadata = manager.get_session_metadata(session_id)
        assert metadata["message_count"] == 2


class TestDeleteSession:
    """Tests for delete_session() method"""

    def test_delete_existing_session(self):
        """Test deleting existing session returns True"""
        manager = MemorySessionManager()
        session_id = manager.create_session()

        result = manager.delete_session(session_id)
        assert result is True
        assert session_id not in manager.sessions

    def test_delete_non_existent_session(self):
        """Test deleting non-existent session returns False"""
        manager = MemorySessionManager()
        fake_id = "00000000-0000-0000-0000-000000000000"

        result = manager.delete_session(fake_id)
        assert result is False

    def test_delete_session_removes_from_storage(self):
        """Test that deleted session is removed from storage"""
        manager = MemorySessionManager()
        session_id = manager.create_session()

        assert session_id in manager.sessions
        manager.delete_session(session_id)
        assert session_id not in manager.sessions

    def test_delete_session_with_messages(self):
        """Test deleting session with conversation history"""
        manager = MemorySessionManager()
        session_id = manager.create_session()

        manager.add_message(session_id, "user", "Hello!")
        manager.delete_session(session_id)

        assert session_id not in manager.sessions


class TestCleanupExpiredSessions:
    """Tests for cleanup_expired_sessions() method"""

    def test_cleanup_removes_expired_sessions(self):
        """Test that cleanup removes expired sessions"""
        manager = MemorySessionManager(session_ttl_seconds=1)

        # Create multiple sessions
        session_ids = [manager.create_session() for _ in range(3)]

        # Wait for expiry
        time.sleep(1.1)

        # Cleanup
        removed = manager.cleanup_expired_sessions()

        assert removed == 3
        for session_id in session_ids:
            assert session_id not in manager.sessions

    def test_cleanup_keeps_non_expired_sessions(self):
        """Test that cleanup keeps non-expired sessions"""
        manager = MemorySessionManager(session_ttl_seconds=3600)

        session_ids = [manager.create_session() for _ in range(3)]

        removed = manager.cleanup_expired_sessions()

        assert removed == 0
        for session_id in session_ids:
            assert session_id in manager.sessions

    def test_cleanup_mixed_expired_and_active(self):
        """Test cleanup with mix of expired and active sessions"""
        manager = MemorySessionManager(session_ttl_seconds=2)

        # Create first batch
        expired_ids = [manager.create_session() for _ in range(2)]

        # Wait a bit
        time.sleep(2.1)

        # Create second batch (not expired)
        active_ids = [manager.create_session() for _ in range(2)]

        # Cleanup
        removed = manager.cleanup_expired_sessions()

        assert removed == 2
        for session_id in expired_ids:
            assert session_id not in manager.sessions
        for session_id in active_ids:
            assert session_id in manager.sessions


class TestGetStats:
    """Tests for get_stats() method"""

    def test_get_stats_empty_manager(self):
        """Test stats for manager with no sessions"""
        manager = MemorySessionManager()

        stats = manager.get_stats()

        assert stats["active_sessions"] == 0
        assert stats["total_messages"] == 0
        assert stats["average_messages_per_session"] == 0

    def test_get_stats_with_sessions(self):
        """Test stats with multiple sessions"""
        manager = MemorySessionManager()

        # Create sessions with messages
        session1 = manager.create_session()
        manager.add_message(session1, "user", "Hello!")
        manager.add_message(session1, "assistant", "Hi!")

        session2 = manager.create_session()
        manager.add_message(session2, "user", "Test!")

        stats = manager.get_stats()

        assert stats["active_sessions"] == 2
        assert stats["total_messages"] == 3
        assert stats["average_messages_per_session"] == 1.5

    def test_get_stats_calculation(self):
        """Test that stats calculations are correct"""
        manager = MemorySessionManager()

        sessions = [manager.create_session() for _ in range(5)]

        # Add different numbers of messages
        for i, session_id in enumerate(sessions):
            for _ in range(i + 1):
                manager.add_message(session_id, "user", f"Message {i}")

        stats = manager.get_stats()

        total_messages = sum(range(1, 6))  # 1+2+3+4+5 = 15
        assert stats["active_sessions"] == 5
        assert stats["total_messages"] == total_messages
        assert stats["average_messages_per_session"] == total_messages / 5


class TestGetSessionManager:
    """Tests for get_session_manager() global function"""

    def test_get_session_manager_returns_instance(self):
        """Test that get_session_manager returns MemorySessionManager"""
        manager = get_session_manager()
        assert isinstance(manager, MemorySessionManager)

    def test_get_session_manager_singleton(self):
        """Test that get_session_manager returns same instance"""
        manager1 = get_session_manager()
        manager2 = get_session_manager()

        assert manager1 is manager2

    def test_get_session_manager_custom_ttl(self):
        """Test get_session_manager with custom TTL"""
        # Reset global instance first
        import apps.common.memory_session

        apps.common.memory_session._session_manager = None

        manager = get_session_manager(session_ttl_seconds=1800)
        assert manager.session_ttl == timedelta(seconds=1800)

        # Reset for other tests
        apps.common.memory_session._session_manager = None


class TestThreadSafety:
    """Tests for thread safety (basic tests)"""

    def test_concurrent_session_creation(self):
        """Test creating sessions from multiple threads"""
        import threading

        manager = MemorySessionManager()
        session_ids = []

        def create_sessions():
            for _ in range(10):
                session_id = manager.create_session()
                session_ids.append(session_id)

        threads = [threading.Thread(target=create_sessions) for _ in range(5)]

        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        # All sessions should be unique
        assert len(session_ids) == 50
        assert len(set(session_ids)) == 50

    def test_concurrent_message_addition(self):
        """Test adding messages from multiple threads"""
        import threading

        manager = MemorySessionManager()
        session_id = manager.create_session()

        def add_messages():
            for i in range(10):
                manager.add_message(session_id, "user", f"Message {i}")

        threads = [threading.Thread(target=add_messages) for _ in range(3)]

        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        # Should have 30 messages total
        session = manager.sessions[session_id]
        assert session["message_count"] == 30
        assert len(session["conversation_history"]) == 30


class TestEdgeCases:
    """Tests for edge cases and error conditions"""

    def test_very_short_ttl(self):
        """Test manager with very short TTL"""
        manager = MemorySessionManager(session_ttl_seconds=1)
        session_id = manager.create_session()

        assert manager.session_exists(session_id)
        time.sleep(1.1)
        assert not manager.session_exists(session_id)

    def test_empty_message_content(self):
        """Test adding message with empty content"""
        manager = MemorySessionManager()
        session_id = manager.create_session()

        result = manager.add_message(session_id, "user", "")
        assert result is True

        history = manager.get_conversation_history(session_id)
        assert history[0]["content"] == ""

    def test_large_message_content(self):
        """Test adding message with large content"""
        manager = MemorySessionManager()
        session_id = manager.create_session()

        large_content = "x" * 10000
        result = manager.add_message(session_id, "user", large_content)
        assert result is True

        history = manager.get_conversation_history(session_id)
        assert history[0]["content"] == large_content

    def test_many_messages_in_session(self):
        """Test session with many messages"""
        manager = MemorySessionManager()
        session_id = manager.create_session()

        # Add 1000 messages
        for i in range(1000):
            manager.add_message(session_id, "user", f"Message {i}")

        session = manager.sessions[session_id]
        assert session["message_count"] == 1000
        assert len(session["conversation_history"]) == 1000

    def test_special_characters_in_content(self):
        """Test messages with special characters"""
        manager = MemorySessionManager()
        session_id = manager.create_session()

        special_content = "Hello! 你好 🎉 <script>alert('xss')</script>"
        manager.add_message(session_id, "user", special_content)

        history = manager.get_conversation_history(session_id)
        assert history[0]["content"] == special_content

    def test_zero_ttl(self):
        """Test manager with zero TTL"""
        import time

        manager = MemorySessionManager(session_ttl_seconds=0)
        session_id = manager.create_session()

        # Add tiny delay to ensure expiry time has passed
        time.sleep(0.001)

        # Should expire immediately after the delay
        assert not manager.session_exists(session_id)
