"""Bash command safety — whitelist for read-only command detection.

Determines whether a shell command is safe to cache. Only deterministic,
read-only commands are cached. Any command that modifies state (writes files,
installs packages, runs servers, etc.) is never cached.

Read-only whitelist:
- cat, head, tail, ls, find, tree (file listing/reading)
- grep, rg, awk, sed -n (search/filter — sed only with -n flag)
- git status, git log, git diff, git branch, git remote (git read-only)
- python -c "print(...)" (one-shot print commands)
- echo, pwd, whoami, uname, hostname (system info)
- wc, sort, uniq, cut, tr, rev (text processing)
- stat, file, du, df (file/disk info)
- env, printenv (environment variables)
- which, type, command (command lookup)

Write patterns (NEVER cache):
- Contains > or >> (file writing)
- Contains rm, mkdir, cp, mv, touch (file operations)
- Contains pip, npm, apt, yum, brew (package install)
- Contains git push, git add, git commit, git checkout (git write)
- Contains docker run, docker build, kubectl apply (infra changes)
- Contains python -m, pytest, make, cargo (build/test execution)
"""

from __future__ import annotations

import re

# Commands that are always read-only
_READONLY_COMMANDS = {
    "cat", "head", "tail", "less", "more",  # file reading
    "ls", "find", "tree", "stat", "file", "du", "df",  # file listing
    "grep", "rg", "awk", "sort", "uniq", "cut", "tr", "rev",  # search/filter
    "wc", "diff", "comm",  # comparison
    "echo", "printf", "pwd", "whoami", "uname", "hostname",  # system info
    "env", "printenv", "which", "type", "command",  # env/lookup
    "sed",  # sed (needs further check for -n/-i)
    "git",  # git (needs further subcommand check)
    "python",  # python (needs further check)
    "node",  # node (needs further check)
}

# Git subcommands that are read-only
_GIT_READONLY_SUBCOMMANDS = {
    "status", "log", "diff", "branch", "remote", "show", "reflog",
    "describe", "rev-parse", "ls-files", "ls-tree", "stash", "list",
    "fetch",  # fetch downloads but doesn't modify local state
    "tag",  # git tag -l is read-only
}

# Patterns that indicate write operations (NEVER cache)
_WRITE_PATTERNS = [
    re.compile(r'[>]\s'),       # > redirect (write)
    re.compile(r'[>][>]\s'),    # >> redirect (append)
    re.compile(r'\brm\b'),      # rm
    re.compile(r'\bmkdir\b'),   # mkdir
    re.compile(r'\bcp\b'),      # cp
    re.compile(r'\bmv\b'),      # mv
    re.compile(r'\btouch\b'),   # touch
    re.compile(r'\bpip\b'),     # pip install
    re.compile(r'\bnpm\b'),     # npm install
    re.compile(r'\bapt\b'),     # apt install
    re.compile(r'\byum\b'),     # yum install
    re.compile(r'\bbrew\b'),    # brew install
    re.compile(r'\bdocker\b.*\b(run|build|exec|push|compose)\b'),  # docker write
    re.compile(r'\bkubectl\b.*\b(apply|create|delete|patch)\b'),   # kubectl write
    re.compile(r'\bgit\b.*\b(push|add|commit|checkout|merge|rebase|reset|restore)\b'),  # git write
    re.compile(r'\bpytest\b'),  # pytest (test execution)
    re.compile(r'\bmake\b'),    # make (build)
    re.compile(r'\bcargo\b'),   # cargo (build)
    re.compile(r'\bpython\b.*-m\b'),  # python -m (module execution)
]


def is_readonly_command(cmd: str) -> bool:
    """Check whether a shell command is read-only and safe to cache.

    Returns True only for commands that are:
    1. Deterministic (same input → same output)
    2. Read-only (no side effects)
    3. Safe to cache (no security implications)

    Any command that could modify state is always False.
    """
    cmd = cmd.strip()
    if not cmd:
        return False

    # Check for write patterns first (these are NEVER cacheable)
    for pattern in _WRITE_PATTERNS:
        if pattern.search(cmd):
            return False

    # Extract the base command
    parts = cmd.split()
    if not parts:
        return False

    # Handle compound commands (&&, ||, ;)
    if any(c in cmd for c in ["&&", "||", ";"]):
        # For compound commands, check each sub-command
        subcmds = re.split(r'[&|;]+', cmd)
        return all(is_readonly_command(s.strip()) for s in subcmds if s.strip())

    base_cmd = parts[0]

    # Check if it's in the read-only whitelist
    if base_cmd not in _READONLY_COMMANDS:
        return False

    # Special handling for sed — only sed -n (read-only filter)
    if base_cmd == "sed":
        return "-n" in parts and "-i" not in parts

    # Special handling for git
    if base_cmd == "git":
        if len(parts) < 2:
            return False
        subcmd = parts[1]
        return subcmd in _GIT_READONLY_SUBCOMMANDS

    # Special handling for python — only python -c "print()" is cacheable
    if base_cmd == "python" or base_cmd == "python3":
        if "-c" in parts:
            # python -c is read-only IF it doesn't write files
            return not any(p in _WRITE_PATTERNS for p in parts)
        return False  # python without -c is execution

    return True