"""Task tools — LangChain BaseTool migration (Create/Get/List/Update)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from cc.langgraph.tools_base import CCBaseTool


@dataclass
class Task:
    """A tracked task."""
    id: str
    subject: str
    description: str = ""
    status: str = "pending"


class TaskStore:
    """In-memory task storage shared across all task tools."""
    def __init__(self) -> None:
        self._tasks: dict[str, Task] = {}

    def create(self, subject: str, description: str = "") -> Task:
        task = Task(id=str(uuid4())[:8], subject=subject, description=description)
        self._tasks[task.id] = task
        return task

    def get(self, task_id: str) -> Task | None:
        return self._tasks.get(task_id)

    def list_all(self) -> list[Task]:
        return list(self._tasks.values())

    def update(self, task_id: str, **kwargs: Any) -> Task | None:
        task = self._tasks.get(task_id)
        if task is None:
            return None
        for key, value in kwargs.items():
            if hasattr(task, key):
                setattr(task, key, value)
        return task


_store = TaskStore()


def get_task_store() -> TaskStore:
    return _store


# --- TaskCreateTool ---

class TaskCreateInput(BaseModel):
    subject: str = Field(description="Task title")
    description: str = Field(default="", description="Task details")


class TaskCreateTool(CCBaseTool):
    name: str = "TaskCreate"
    description: str = "Create a new task to track progress."
    args_schema: type[TaskCreateInput] = TaskCreateInput

    store: TaskStore = _store

    def _run(self, subject: str, description: str = "") -> str:
        raise NotImplementedError("Use _arun for async execution")

    async def _arun(self, subject: str, description: str = "") -> str:
        if not subject:
            return "Error: subject is required"
        task = self.store.create(subject, description)
        return f"Task #{task.id} created: {task.subject}"


# --- TaskGetTool ---

class TaskGetInput(BaseModel):
    taskId: str = Field(description="Task ID")


class TaskGetTool(CCBaseTool):
    name: str = "TaskGet"
    description: str = "Get details of a task by ID."
    args_schema: type[TaskGetInput] = TaskGetInput

    store: TaskStore = _store

    def _run(self, taskId: str) -> str:
        raise NotImplementedError("Use _arun for async execution")

    async def _arun(self, taskId: str) -> str:
        task = self.store.get(taskId)
        if task is None:
            return f"Error: Task {taskId} not found"
        return json.dumps({"id": task.id, "subject": task.subject, "description": task.description, "status": task.status})


# --- TaskListTool ---

class TaskListInput(BaseModel):
    pass


class TaskListTool(CCBaseTool):
    name: str = "TaskList"
    description: str = "List all tasks."
    args_schema: type[TaskListInput] = TaskListInput

    store: TaskStore = _store

    def _run(self) -> str:
        raise NotImplementedError("Use _arun for async execution")

    async def _arun(self) -> str:
        tasks = self.store.list_all()
        if not tasks:
            return "No tasks"
        lines = [f"#{t.id} [{t.status}] {t.subject}" for t in tasks]
        return "\n".join(lines)


# --- TaskUpdateTool ---

class TaskUpdateInput(BaseModel):
    taskId: str = Field(description="Task ID")
    status: str | None = Field(default=None, description="New status")
    subject: str | None = Field(default=None, description="New subject")


class TaskUpdateTool(CCBaseTool):
    name: str = "TaskUpdate"
    description: str = "Update a task's status or details."
    args_schema: type[TaskUpdateInput] = TaskUpdateInput

    store: TaskStore = _store

    def _run(self, taskId: str, status: str | None = None, subject: str | None = None) -> str:
        raise NotImplementedError("Use _arun for async execution")

    async def _arun(self, taskId: str, status: str | None = None, subject: str | None = None) -> str:
        updates = {}
        if status is not None:
            updates["status"] = status
        if subject is not None:
            updates["subject"] = subject
        task = self.store.update(taskId, **updates)
        if task is None:
            return f"Error: Task {taskId} not found"
        return f"Task #{task.id} updated: [{task.status}] {task.subject}"
