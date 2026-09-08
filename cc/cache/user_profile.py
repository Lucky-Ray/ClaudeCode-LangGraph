"""User profile cache — structured preference fields cached in Redis.

Parses "user" type memories into structured preference fields and caches
them in a Redis hash for fast injection into system prompts.

Instead of injecting multiple verbose .md memory files, the prompt gets
a concise "User Profile" section like:
  "User prefers Python, terse code, zh-CN, VS Code"

Redis key format: cc:user_profile:{user_id}
Hash fields: preferred_language, code_style, shell, editor, timezone, etc.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, asdict
from typing import Any

logger = logging.getLogger(__name__)

# Preference field names and keyword patterns for extraction
PREFERENCE_FIELDS: dict[str, list[str]] = {
    "preferred_language": ["language", "prefer python", "prefer go", "prefer rust",
                           "prefer javascript", "prefer typescript", "prefer java",
                           "speaks", "writes in", "uses python", "uses go"],
    "code_style": ["terse", "verbose", "concise", "minimal", "detailed",
                   "clean code", "comment-heavy", "self-documenting",
                   "prefer short", "prefer long"],
    "shell": ["shell", "bash", "zsh", "powershell", "fish", "cmd"],
    "editor": ["editor", "vs code", "vscode", "vim", "neovim", "emacs",
               "jetbrains", "idea", "sublime"],
    "timezone": ["timezone", "tz", "utc", "gmt", "pst", "est", "cst"],
    "communication": ["zh-cn", "en", "english", "chinese", "japanese",
                      "zh", "中文", "日语", "respond in", "reply in"],
    "framework": ["react", "vue", "angular", "next.js", "django",
                  "flask", "fastapi", "spring"],
}

# Direct value extraction patterns
_LANGUAGE_MAP = {
    "python": "Python", "go": "Go", "rust": "Rust",
    "javascript": "JavaScript", "typescript": "TypeScript",
    "java": "Java", "ruby": "Ruby", "cpp": "C++",
    "c": "C", "swift": "Swift", "kotlin": "Kotlin",
}
_STYLE_MAP = {
    "terse": "terse", "verbose": "verbose", "concise": "concise",
    "minimal": "minimal", "detailed": "detailed",
    "clean code": "clean", "comment-heavy": "comment-heavy",
}
_SHELL_MAP = {
    "bash": "bash", "zsh": "zsh", "powershell": "PowerShell",
    "fish": "fish", "cmd": "cmd",
}
_EDITOR_MAP = {
    "vs code": "VS Code", "vscode": "VS Code", "vim": "Vim",
    "neovim": "Neovim", "emacs": "Emacs", "jetbrains": "JetBrains",
    "idea": "IntelliJ IDEA", "sublime": "Sublime Text",
}


@dataclass
class UserProfile:
    """Structured user preference fields extracted from memory content."""
    preferred_language: str = ""
    code_style: str = ""
    shell: str = ""
    editor: str = ""
    timezone: str = ""
    communication: str = ""
    framework: str = ""

    def to_dict(self) -> dict[str, str]:
        """Export non-empty fields as dict."""
        return {k: v for k, v in asdict(self).items() if v}

    def summary(self) -> str:
        """Generate concise one-line profile summary for prompt injection.

        Example: "User prefers Python, terse code, zh-CN, VS Code"
        """
        parts = []
        if self.preferred_language:
            parts.append(f"prefers {self.preferred_language}")
        if self.code_style:
            parts.append(self.code_style + " code")
        if self.communication:
            parts.append(self.communication)
        if self.shell:
            parts.append(self.shell)
        if self.editor:
            parts.append(self.editor)
        if self.framework:
            parts.append(self.framework)
        if self.timezone:
            parts.append(self.timezone)

        if not parts:
            return ""
        return "User " + ", ".join(parts)


def extract_preferences(content: str) -> dict[str, str]:
    """Extract structured preference fields from memory content text.

    Uses keyword pattern matching to detect preference indicators.
    Returns dict of {field_name: extracted_value} for matched fields.
    """
    text = content.lower()
    prefs: dict[str, str] = {}

    # Language detection
    for pattern, value in _LANGUAGE_MAP.items():
        if pattern in text:
            prefs["preferred_language"] = value
            break

    # Style detection
    for pattern, value in _STYLE_MAP.items():
        if pattern in text:
            prefs["code_style"] = value
            break

    # Shell detection
    for pattern, value in _SHELL_MAP.items():
        if pattern in text:
            prefs["shell"] = value
            break

    # Editor detection
    for pattern, value in _EDITOR_MAP.items():
        if pattern in text:
            prefs["editor"] = value
            break

    # Timezone detection
    tz_patterns = ["utc", "gmt", "pst", "est", "cst", "timezone"]
    for pattern in tz_patterns:
        if pattern in text:
            # Try to extract the actual timezone value
            import re
            tz_match = re.search(r'(timezone|tz)[:\s=]+([a-z+/0-9]+)', text)
            if tz_match:
                prefs["timezone"] = tz_match.group(2).upper()
            else:
                prefs["timezone"] = pattern.upper()
            break

    # Communication language detection — require context words to avoid false matches
    comm_context = ["respond", "reply", "speak", "communicate", "language", "prefer",
                    "write", "language:", "in ", "language is"]
    has_comm_context = any(ctx in text for ctx in comm_context)
    if has_comm_context:
        comm_patterns = {"zh-cn": "zh-CN", "english": "English",
                         "chinese": "zh-CN", "中文": "zh-CN", "japanese": "Japanese",
                         "日语": "Japanese"}
        for pattern, value in comm_patterns.items():
            if pattern in text:
                prefs["communication"] = value
                break

    # Framework detection
    fw_patterns = {"react": "React", "vue": "Vue", "angular": "Angular",
                   "next.js": "Next.js", "django": "Django", "flask": "Flask",
                   "fastapi": "FastAPI", "spring": "Spring"}
    for pattern, value in fw_patterns.items():
        if pattern in text:
            prefs["framework"] = value
            break

    return prefs


class UserProfileCache:
    """Redis hash-backed cache for user profile preferences.

    Key format: cc:user_profile:{user_id}
    Hash fields: preferred_language, code_style, shell, editor, etc.

    Falls back gracefully when Redis is unavailable.
    """

    def __init__(
        self,
        redis_url: str = "redis://localhost:6379/0",
        ttl: int = 86400 * 7,  # 7-day TTL (preferences change slowly)
    ) -> None:
        self._redis_url = redis_url
        self._ttl = ttl
        self._client = None
        self._available = False
        self._connect()

    def _connect(self) -> None:
        """Try to connect to Redis; mark unavailable on failure."""
        try:
            import redis
            self._client = redis.Redis.from_url(self._redis_url, decode_responses=True)
            self._client.ping()
            self._available = True
        except Exception as exc:
            logger.debug("UserProfileCache Redis unavailable: %s", exc)
            self._client = None
            self._available = False

    @property
    def available(self) -> bool:
        return self._available

    def _key(self, user_id: str) -> str:
        return f"cc:user_profile:{user_id}"

    def get(self, user_id: str) -> UserProfile:
        """Get cached user profile from Redis hash.

        Returns UserProfile with empty fields when Redis unavailable.
        """
        if not self._available or self._client is None:
            return UserProfile()

        try:
            data = self._client.hgetall(self._key(user_id))
            if data:
                return UserProfile(**{k: v for k, v in data.items() if v})
        except Exception as exc:
            logger.warning("UserProfileCache get failed: %s", exc)

        return UserProfile()

    def set(self, user_id: str, profile: UserProfile) -> None:
        """Write user profile to Redis hash."""
        if not self._available or self._client is None:
            return

        try:
            data = profile.to_dict()
            key = self._key(user_id)
            self._client.hset(key, mapping=data)
            self._client.expire(key, self._ttl)
        except Exception as exc:
            logger.warning("UserProfileCache set failed: %s", exc)

    def update_from_content(self, user_id: str, content: str) -> UserProfile:
        """Extract preferences from content and merge into cached profile.

        Returns the merged profile (existing + new fields).
        """
        existing = self.get(user_id)
        new_prefs = extract_preferences(content)

        # Merge: new values override existing
        merged_dict = existing.to_dict()
        merged_dict.update(new_prefs)
        merged = UserProfile(**merged_dict)

        self.set(user_id, merged)
        return merged

    def clear(self, user_id: str) -> None:
        """Clear cached profile for a user."""
        if not self._available or self._client is None:
            return

        try:
            self._client.delete(self._key(user_id))
        except Exception as exc:
            logger.warning("UserProfileCache clear failed: %s", exc)