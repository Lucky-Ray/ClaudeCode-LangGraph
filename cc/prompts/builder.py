"""System prompt assembly.

Corresponds to TS: utils/systemPrompt.ts + constants/prompts.ts getSystemPrompt().
"""

from __future__ import annotations

import logging
import os
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .sections import (
    SUMMARIZE_TOOL_RESULTS,
    build_memory_prompt,
    get_actions_section,
    get_doing_tasks_section,
    get_intro_section,
    get_output_efficiency_section,
    get_system_section,
    get_tone_style_section,
    get_using_tools_section,
)

if TYPE_CHECKING:
    from cc.cache.prompt_cache import PromptCache

logger = logging.getLogger(__name__)


def _get_user_profile_section(cfg: Any) -> str | None:
    """Get user profile section for system prompt injection (Batch 38).

    Returns a concise "User Profile" section from cached preferences,
    or None if no profile available or Redis unavailable.
    """
    try:
        from cc.cache.user_profile import UserProfileCache

        cache = UserProfileCache(redis_url=cfg.redis_url)
        user_id = cfg.user_id or "default"
        profile = cache.get(user_id)
        summary = profile.summary()
        if not summary:
            return None

        return f"# User Profile\n{summary}"
    except Exception:
        # Redis unavailable → skip profile section (graceful degradation)
        return None


def compute_env_info(
    cwd: str,
    model: str,
    is_git: bool | None = None,
) -> str:
    """Compute environment information section.

    Corresponds to TS: constants/prompts.ts computeSimpleEnvInfo().
    """
    if is_git is None:
        is_git = Path(cwd, ".git").exists()

    shell = os.environ.get("SHELL", "unknown")
    shell_name = "zsh" if "zsh" in shell else ("bash" if "bash" in shell else shell)

    try:
        uname_sr = f"{platform.system()} {platform.release()}"
    except Exception:
        uname_sr = "Unknown"

    today = datetime.now(UTC).strftime("%Y-%m-%d")

    return f"""# Environment
You have been invoked in the following environment:
 - Primary working directory: {cwd}
  - Is a git repository: {is_git}
 - Platform: {platform.system().lower()}
 - Shell: {shell_name}
 - OS Version: {uname_sr}
 - You are powered by the model {model}.
 - The current date is {today}."""


def _assemble_static_sections() -> list[str]:
    """Assemble the 8 static sections that rarely change."""
    return [
        get_intro_section(),
        get_system_section(),
        get_doing_tasks_section(),
        get_actions_section(),
        get_using_tools_section(),
        get_tone_style_section(),
        get_output_efficiency_section(),
    ]


def build_system_prompt(
    cwd: str,
    model: str,
    claude_md_content: str | None = None,
    memory_dir: str | None = None,
    memory_index_content: str | None = None,
    skills_summary: str | None = None,
    prompt_cache: PromptCache | None = None,
    claude_md_file_hash: str | None = None,
    cfg: Any | None = None,
    rag_memory_mode: str = "full",
) -> list[str]:
    """Build the complete system prompt.

    Corresponds to TS: constants/prompts.ts getSystemPrompt().

    When *prompt_cache* is provided and Redis is available, the static and
    semistatic layers are served from cache if the content hash / file hash
    match, skipping redundant section assembly and CLAUDE.md file reads.

    Args:
        cwd: Current working directory.
        model: Model identifier string.
        claude_md_content: Loaded CLAUDE.md text (if any).
        memory_dir: Absolute path to the memory directory (enables memory prompt).
        memory_index_content: Content of MEMORY.md index file (if exists).
        skills_summary: Short progressive-disclosure skills listing (if any).
        prompt_cache: Optional PromptCache instance for Redis-backed caching.
        claude_md_file_hash: Pre-computed file hash for CLAUDE.md invalidation.

    Returns a list of prompt sections that are joined by the API layer.
    """
    # --- Static layer (Section 1-8) ---
    static_from_cache: str | None = None
    if prompt_cache is not None and prompt_cache.available:
        static_from_cache = prompt_cache.get_static_prompt(cwd)

    if static_from_cache is not None:
        static_text = static_from_cache
    else:
        static_sections = _assemble_static_sections()
        static_text = "\n\n".join(s for s in static_sections if s)
        # Store in cache for next turn
        if prompt_cache is not None and prompt_cache.available:
            prompt_cache.set_static_prompt(cwd, static_text)

    # --- Semistatic layer (CLAUDE.md) ---
    semistatic_text: str | None = None
    if prompt_cache is not None and prompt_cache.available and claude_md_file_hash is not None:
        cached_text, cached_hash = prompt_cache.get_semistatic_prompt(cwd)
        if cached_text is not None and cached_hash == claude_md_file_hash:
            semistatic_text = cached_text

    # --- Dynamic layer (always assembled fresh) ---
    dynamic_sections: list[str | None] = [
        compute_env_info(cwd, model),
        SUMMARIZE_TOOL_RESULTS,
    ]

    # User Profile section (Batch 38: concise preference injection)
    if cfg is None:
        from cc.config import get_config
        cfg = get_config()
    if cfg.user_profile_cache_enabled:
        profile_text = _get_user_profile_section(cfg)
        if profile_text:
            dynamic_sections.append(profile_text)

    if memory_dir:
        dynamic_sections.append(build_memory_prompt(memory_dir, memory_index_content, rag_mode=(rag_memory_mode != "full")))

    if skills_summary:
        dynamic_sections.append(skills_summary)

    # CLAUDE.md — use cached semistatic or assemble from provided content
    if semistatic_text is not None:
        dynamic_sections.append(semistatic_text)
    elif claude_md_content:
        claude_md_section = f"""# CLAUDE.md
Codebase and user instructions are shown below. Be sure to adhere to these instructions.

{claude_md_content}"""
        dynamic_sections.append(claude_md_section)
        # Cache the semistatic layer for next turn
        if prompt_cache is not None and prompt_cache.available and claude_md_file_hash is not None:
            prompt_cache.set_semistatic_prompt(cwd, claude_md_section, claude_md_file_hash)

    # Combine: static (cached or fresh) + dynamic (always fresh)
    result: list[str] = []
    if static_text:
        result.append(static_text)
    result.extend(s for s in dynamic_sections if s is not None)
    return result
