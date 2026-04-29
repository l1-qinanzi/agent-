#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
madev.py - 单文件多 Agent 协同开发自动化系统

特点：
- 纯标准库，无第三方依赖。
- 默认 mock 模式可离线运行，能自动生成一个带测试的 Todo CLI 示例项目。
- 支持 OpenAI 兼容 Chat Completions API。
- 多角色 Agent：PM、架构师、开发、测试、审查、修复、DevOps、文档。
- Workspace 沙箱：所有读写都限制在工作目录内。
- SQLite 记录运行历史、消息、文件变更、命令输出。
- 自动执行白名单命令，带超时和输出截断。

快速开始：
    python madev.py init -w ./demo
    python madev.py run -w ./demo -r "开发一个带测试的命令行待办事项系统"
    python madev.py inspect -w ./demo

真实模型模式：
    export MADEV_PROVIDER=openai_compatible
    export MADEV_API_KEY="你的key"
    export MADEV_BASE_URL="https://api.openai.com/v1"
    export MADEV_MODEL="gpt-4.1-mini 或其他模型"
    python madev.py run -w ./app -r "开发一个 FastAPI 任务管理系统，带测试和 README"
"""
from __future__ import annotations

import argparse
import datetime as dt
import difflib
import fnmatch
import json
import os
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sid(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2)


def trunc(s: Optional[str], n: int = 12000) -> str:
    s = s or ""
    return s if len(s) <= n else s[:n] + f"\n...[truncated {len(s)-n} chars]"


def is_inside(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def load_json_loose(text: str) -> Dict[str, Any]:
    """从模型输出中尽量提取 JSON 对象。"""
    text = text.strip()
    if not text:
        return {}
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else {"raw": obj}
    except Exception:
        pass

    blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    for b in blocks:
        try:
            return json.loads(b)
        except Exception:
            pass

    starts = [i for i, c in enumerate(text) if c == "{"]
    for st in starts:
        depth = 0
        ins = False
        esc = False
        for i in range(st, len(text)):
            ch = text[i]
            if ins:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    ins = False
            else:
                if ch == '"':
                    ins = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(text[st:i + 1])
                        except Exception:
                            break

    return {
        "summary": "模型没有返回可解析 JSON，原文已保存。",
        "raw_text": text,
        "file_changes": [],
        "commands": [],
        "issues": ["invalid_json"],
        "confidence": 0.0,
    }


def as_list(x: Any) -> List[Any]:
    if x is None:
        return []
    return x if isinstance(x, list) else [x]


@dataclass
class RunConfig:
    provider: str = "mock"
    model: str = "mock-model"
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "MADEV_API_KEY"
    max_rounds: int = 2
    max_parallel_devs: int = 2
    command_timeout: int = 60
    auto_run: bool = True
    max_context_chars: int = 60000
    max_file_read_chars: int = 14000
    allowed_commands: List[str] = field(default_factory=lambda: [
        "python", "python3", "pytest", "node", "npm", "pnpm", "yarn", "go", "cargo",
        "mvn", "gradle", "git", "ls", "dir", "cat", "echo"
    ])
    ignored_dirs: List[str] = field(default_factory=lambda: [
        ".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache",
        "dist", "build", ".mypy_cache", ".ruff_cache"
    ])

    @classmethod
    def from_env(cls) -> "RunConfig":
        c = cls()
        c.provider = os.getenv("MADEV_PROVIDER", c.provider)
        c.model = os.getenv("MADEV_MODEL", c.model)
        c.base_url = os.getenv("MADEV_BASE_URL", c.base_url).rstrip("/")
        c.api_key_env = os.getenv("MADEV_API_KEY_ENV", c.api_key_env)
        if os.getenv("MADEV_MAX_ROUNDS"):
            c.max_rounds = int(os.getenv("MADEV_MAX_ROUNDS", str(c.max_rounds)))
        if os.getenv("MADEV_TIMEOUT"):
            c.command_timeout = int(os.getenv("MADEV_TIMEOUT", str(c.command_timeout)))
        if os.getenv("MADEV_AUTO_RUN"):
            c.auto_run = os.getenv("MADEV_AUTO_RUN", "true").lower() in {"1", "true", "yes", "y"}
        return c


@dataclass
class AgentSpec:
    key: str
    name: str
    goal: str
    system: str
    temperature: float = 0.2


@dataclass
class AgentResult:
    agent: str
    summary: str
    data: Dict[str, Any] = field(default_factory=dict)
    file_changes: List[Dict[str, Any]] = field(default_factory=list)
    commands: List[Dict[str, Any]] = field(default_factory=list)
    issues: List[str] = field(default_factory=list)
    confidence: float = 0.0
    raw_text: str = ""


@dataclass
class CommandResult:
    cmd: str
    ok: bool
    exit_code: int
    stdout: str
    stderr: str
    duration: float


class Store:
    def __init__(self, db: Path):
        self.db = db
        self.db.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.init()

    def con(self) -> sqlite3.Connection:
        c = sqlite3.connect(str(self.db))
        c.row_factory = sqlite3.Row
        return c

    def init(self) -> None:
        with self.con() as c:
            c.executescript("""
            CREATE TABLE IF NOT EXISTS runs(
              run_id TEXT PRIMARY KEY,
              requirement TEXT NOT NULL,
              status TEXT NOT NULL,
              started_at TEXT NOT NULL,
              finished_at TEXT,
              config_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS messages(
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              run_id TEXT NOT NULL,
              ts TEXT NOT NULL,
              agent TEXT NOT NULL,
              role TEXT NOT NULL,
              content TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS artifacts(
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              run_id TEXT NOT NULL,
              ts TEXT NOT NULL,
              path TEXT NOT NULL,
              action TEXT NOT NULL,
              size_bytes INTEGER NOT NULL,
              preview TEXT
            );
            CREATE TABLE IF NOT EXISTS commands(
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              run_id TEXT NOT NULL,
              ts TEXT NOT NULL,
              cmd TEXT NOT NULL,
              ok INTEGER NOT NULL,
              exit_code INTEGER NOT NULL,
              duration REAL NOT NULL,
              stdout TEXT,
              stderr TEXT
            );
            """)

    def start_run(self, run_id: str, requirement: str, cfg: RunConfig) -> None:
        with self.lock, self.con() as c:
            c.execute(
                "INSERT INTO runs VALUES(?,?,?,?,?,?)",
                (run_id, requirement, "running", now(), None, dumps(asdict(cfg))),
            )

    def finish_run(self, run_id: str, status: str) -> None:
        with self.lock, self.con() as c:
            c.execute("UPDATE runs SET status=?, finished_at=? WHERE run_id=?", (status, now(), run_id))

    def msg(self, run_id: str, agent: str, role: str, content: str) -> None:
        with self.lock, self.con() as c:
            c.execute(
                "INSERT INTO messages(run_id,ts,agent,role,content) VALUES(?,?,?,?,?)",
                (run_id, now(), agent, role, trunc(content, 50000)),
            )

    def artifact(self, run_id: str, path: str, action: str, content: str) -> None:
        with self.lock, self.con() as c:
            c.execute(
                "INSERT INTO artifacts(run_id,ts,path,action,size_bytes,preview) VALUES(?,?,?,?,?,?)",
                (run_id, now(), path, action, len((content or "").encode("utf-8")), trunc(content, 2000)),
            )

    def command(self, run_id: str, r: CommandResult) -> None:
        with self.lock, self.con() as c:
            c.execute(
                "INSERT INTO commands(run_id,ts,cmd,ok,exit_code,duration,stdout,stderr) VALUES(?,?,?,?,?,?,?,?)",
                (run_id, now(), r.cmd, 1 if r.ok else 0, r.exit_code, r.duration, trunc(r.stdout), trunc(r.stderr)),
            )

    def latest(self, limit: int = 10) -> List[sqlite3.Row]:
        with self.con() as c:
            return list(c.execute("SELECT * FROM runs ORDER BY started_at DESC LIMIT ?", (limit,)))

    def details(self, run_id: str) -> Dict[str, Any]:
        with self.con() as c:
            run = c.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
            if not run:
                return {"error": "run not found"}
            msgs = [dict(x) for x in c.execute("SELECT * FROM messages WHERE run_id=? ORDER BY id", (run_id,))]
            arts = [dict(x) for x in c.execute("SELECT * FROM artifacts WHERE run_id=? ORDER BY id", (run_id,))]
            cmds = [dict(x) for x in c.execute("SELECT * FROM commands WHERE run_id=? ORDER BY id", (run_id,))]
            return {"run": dict(run), "messages": msgs, "artifacts": arts, "commands": cmds}


class Workspace:
    def __init__(self, root: Path, ignored_dirs: Sequence[str], max_read: int):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.ignored_dirs = set(ignored_dirs)
        self.max_read = max_read

    def resolve(self, rel: str) -> Path:
        if not rel or rel.strip() == "":
            raise ValueError("empty path")
        p = (self.root / rel).resolve()
        if not is_inside(p, self.root):
            raise ValueError(f"path escapes workspace: {rel}")
        return p

    def write(self, rel: str, content: str) -> str:
        p = self.resolve(rel)
        old = p.read_text(encoding="utf-8", errors="replace") if p.exists() and p.is_file() else ""
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content or "", encoding="utf-8")
        return "\n".join(difflib.unified_diff(
            old.splitlines(),
            (content or "").splitlines(),
            fromfile=f"old/{rel}",
            tofile=f"new/{rel}",
            lineterm=""
        ))

    def append(self, rel: str, content: str) -> str:
        p = self.resolve(rel)
        old = p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as f:
            f.write(content or "")
        new = p.read_text(encoding="utf-8", errors="replace")
        return "\n".join(difflib.unified_diff(
            old.splitlines(), new.splitlines(),
            fromfile=f"old/{rel}", tofile=f"new/{rel}", lineterm=""
        ))

    def delete(self, rel: str) -> str:
        p = self.resolve(rel)
        if p.is_dir():
            shutil.rmtree(p)
            return f"deleted directory {rel}"
        if p.exists():
            old = p.read_text(encoding="utf-8", errors="replace") if p.is_file() else ""
            p.unlink()
            return f"deleted file {rel}\n" + trunc(old, 2000)
        return f"not found: {rel}"

    def read(self, rel: str) -> str:
        p = self.resolve(rel)
        if not p.exists():
            return f"[missing] {rel}"
        if p.is_dir():
            return f"[directory] {rel}"
        return trunc(p.read_text(encoding="utf-8", errors="replace"), self.max_read)

    def tree(self, max_files: int = 250) -> str:
        out: List[str] = []
        count = 0
        for base, dirs, files in os.walk(self.root):
            dirs[:] = [d for d in dirs if d not in self.ignored_dirs]
            rel_base = Path(base).resolve().relative_to(self.root)
            depth = 0 if str(rel_base) == "." else len(rel_base.parts)
            for name in sorted(files):
                if count >= max_files:
                    out.append("...[file list truncated]")
                    return "\n".join(out)
                if any(fnmatch.fnmatch(name, pat) for pat in ["*.pyc", "*.sqlite3", "*.db"]):
                    continue
                rel = Path(rel_base) / name if str(rel_base) != "." else Path(name)
                out.append("  " * depth + str(rel).replace("\\", "/"))
                count += 1
        return "\n".join(out) if out else "[empty workspace]"

    def snapshot(self, rel: str) -> None:
        dest = self.resolve(rel)
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True, exist_ok=True)
        for base, dirs, files in os.walk(self.root):
            dirs[:] = [d for d in dirs if d not in self.ignored_dirs and d != ".madev"]
            for f in files:
                src = Path(base) / f
                if is_inside(src, dest):
                    continue
                relp = src.resolve().relative_to(self.root)
                target = dest / relp
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    shutil.copy2(src, target)
                except Exception:
                    pass


class CommandRunner:
    def __init__(self, ws: Workspace, cfg: RunConfig):
        self.ws = ws
        self.cfg = cfg

    def allowed(self, cmd: str) -> Tuple[bool, str]:
        try:
            parts = shlex.split(cmd, posix=os.name != "nt")
        except Exception as e:
            return False, f"cannot parse command: {e}"
        if not parts:
            return False, "empty command"

        root = Path(parts[0]).name.lower()
        root_no_ext = root[:-4] if root.endswith(".exe") else root
        allowed = {x.lower() for x in self.cfg.allowed_commands}

        if root not in allowed and root_no_ext not in allowed:
            return False, f"command not allowed: {parts[0]}"

        blocked_tokens = [" rm ", " rmdir ", " del ", "sudo ", "curl ", "wget ", "ssh ", "scp "]
        normalized = " " + cmd.lower() + " "
        if any(x in normalized for x in blocked_tokens):
            return False, "blocked dangerous/network command"

        return True, "ok"

    def run(self, cmd: str) -> CommandResult:
        ok, reason = self.allowed(cmd)
        if not ok:
            return CommandResult(cmd, False, 126, "", reason, 0.0)

        parts = shlex.split(cmd, posix=os.name != "nt")
        t0 = time.time()
        try:
            p = subprocess.run(
                parts,
                cwd=str(self.ws.root),
                capture_output=True,
                text=True,
                timeout=self.cfg.command_timeout,
                shell=False,
            )
            return CommandResult(cmd, p.returncode == 0, p.returncode, trunc(p.stdout), trunc(p.stderr), time.time() - t0)
        except subprocess.TimeoutExpired as e:
            return CommandResult(cmd, False, 124, trunc(e.stdout), trunc(e.stderr or "timeout"), time.time() - t0)
        except Exception as e:
            return CommandResult(cmd, False, 1, "", str(e), time.time() - t0)


class ModelClient:
    def chat(self, messages: List[Dict[str, str]], temperature: float = 0.2, max_tokens: int = 4000) -> str:
        raise NotImplementedError


class OpenAICompatibleClient(ModelClient):
    def __init__(self, cfg: RunConfig):
        self.cfg = cfg
        self.key = os.getenv(cfg.api_key_env, "")
        if not self.key:
            raise RuntimeError(f"missing API key env: {cfg.api_key_env}")

    def chat(self, messages: List[Dict[str, str]], temperature: float = 0.2, max_tokens: int = 4000) -> str:
        body = {
            "model": self.cfg.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        req = urllib.request.Request(
            self.cfg.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"model http error {e.code}: {detail}")
        return data["choices"][0]["message"]["content"]


TODO_CLI_CODE = r'''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""一个无第三方依赖的 Todo CLI 示例。"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List


@dataclass
class Todo:
    id: int
    title: str
    done: bool = False


class TodoStore:
    def __init__(self, path: str):
        self.path = Path(path).expanduser()

    def load(self) -> List[Todo]:
        if not self.path.exists():
            return []
        data = json.loads(self.path.read_text(encoding="utf-8"))
        return [Todo(**x) for x in data]

    def save(self, todos: List[Todo]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps([asdict(x) for x in todos], ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

    def next_id(self, todos: List[Todo]) -> int:
        return max([x.id for x in todos], default=0) + 1

    def add(self, title: str) -> Todo:
        title = title.strip()
        if not title:
            raise ValueError("title cannot be empty")
        todos = self.load()
        item = Todo(id=self.next_id(todos), title=title)
        todos.append(item)
        self.save(todos)
        return item

    def complete(self, item_id: int) -> Todo:
        todos = self.load()
        for item in todos:
            if item.id == item_id:
                item.done = True
                self.save(todos)
                return item
        raise KeyError(f"todo not found: {item_id}")

    def delete(self, item_id: int) -> None:
        todos = self.load()
        new_todos = [x for x in todos if x.id != item_id]
        if len(new_todos) == len(todos):
            raise KeyError(f"todo not found: {item_id}")
        self.save(new_todos)


def default_data_file() -> str:
    return os.getenv("TODO_FILE", str(Path.home() / ".todo.json"))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Todo CLI")
    p.add_argument("--file", default=default_data_file(), help="JSON data file path")
    sub = p.add_subparsers(dest="cmd", required=True)

    add = sub.add_parser("add", help="add a todo")
    add.add_argument("title")

    sub.add_parser("list", help="list todos")

    done = sub.add_parser("done", help="mark todo as done")
    done.add_argument("id", type=int)

    delete = sub.add_parser("delete", help="delete todo")
    delete.add_argument("id", type=int)

    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    store = TodoStore(args.file)

    try:
        if args.cmd == "add":
            item = store.add(args.title)
            print(f"added #{item.id}: {item.title}")
        elif args.cmd == "list":
            todos = store.load()
            if not todos:
                print("no todos")
            for item in todos:
                mark = "x" if item.done else " "
                print(f"[{mark}] #{item.id} {item.title}")
        elif args.cmd == "done":
            item = store.complete(args.id)
            print(f"done #{item.id}: {item.title}")
        elif args.cmd == "delete":
            store.delete(args.id)
            print(f"deleted #{args.id}")
        return 0
    except Exception as exc:
        print(f"error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


TEST_CODE = r'''import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from todo_cli import TodoStore, main


class TodoStoreTest(unittest.TestCase):
    def test_add_complete_delete(self):
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "todo.json")
            s = TodoStore(path)
            a = s.add("write tests")
            self.assertEqual(a.id, 1)
            self.assertEqual(len(s.load()), 1)

            b = s.complete(1)
            self.assertTrue(b.done)

            s.delete(1)
            self.assertEqual(s.load(), [])

    def test_empty_title_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            s = TodoStore(str(Path(d) / "todo.json"))
            with self.assertRaises(ValueError):
                s.add("   ")

    def test_cli(self):
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "todo.json")
            self.assertEqual(main(["--file", path, "add", "hello"]), 0)
            self.assertEqual(main(["--file", path, "done", "1"]), 0)
            self.assertEqual(main(["--file", path, "delete", "1"]), 0)


if __name__ == "__main__":
    unittest.main()
'''


README_TEXT = """# Todo CLI

这是由多 Agent 自动化系统生成的示例项目。

## 使用

```bash
python todo_cli.py add "学习多 Agent"
python todo_cli.py list
python todo_cli.py done 1
python todo_cli.py delete 1
```

指定数据文件：

```bash
python todo_cli.py --file ./todo.json add "写测试"
```

## 测试

```bash
python -m unittest discover -s tests
```
"""


class MockClient(ModelClient):
    """离线演示模型：根据系统提示中的 Agent Key 返回确定性 JSON。"""

    def chat(self, messages: List[Dict[str, str]], temperature: float = 0.2, max_tokens: int = 4000) -> str:
        text = "\n".join(m["content"] for m in messages)
        m = re.search(r"AGENT_KEY=([a-z_]+)", text)
        key = m.group(1) if m else "unknown"

        if key == "pm":
            return dumps({
                "summary": "已完成需求拆解，建议先交付可运行最小版本，再迭代增强。",
                "data": {
                    "features": ["命令行入口", "新增/列出/完成/删除任务", "JSON 持久化", "单元测试", "README"],
                    "risks": ["需求可能变化", "真实模型输出可能需要修复循环"]
                },
                "file_changes": [{
                    "path": ".madev/taskboard.json",
                    "action": "write",
                    "content": dumps({
                        "todo": ["设计架构", "实现核心功能", "编写测试", "审查和修复", "生成文档"],
                        "doing": [],
                        "done": []
                    })
                }],
                "commands": [],
                "issues": [],
                "confidence": 0.93,
            })

        if key == "architect":
            return dumps({
                "summary": "采用单文件 CLI 应用加 unittest 测试的简单架构。",
                "file_changes": [{
                    "path": "ARCHITECTURE.md",
                    "action": "write",
                    "content": (
                        "# Architecture\n\n"
                        "- `todo_cli.py`: CLI 和业务逻辑。\n"
                        "- `tests/test_todo_cli.py`: 单元测试。\n"
                        "- 数据默认保存在用户指定的 JSON 文件。\n\n"
                        "设计原则：无第三方依赖、函数可测试、CLI 与核心逻辑分离。\n"
                    )
                }],
                "commands": [],
                "issues": [],
                "confidence": 0.91,
            })

        if key == "developer":
            return dumps({
                "summary": "实现 Todo CLI 核心代码。",
                "file_changes": [{"path": "todo_cli.py", "action": "write", "content": TODO_CLI_CODE}],
                "commands": [{"cmd": "python todo_cli.py --help", "purpose": "验证 CLI 可启动"}],
                "issues": [],
                "confidence": 0.9,
            })

        if key == "tester":
            return dumps({
                "summary": "生成 unittest 测试并运行。",
                "file_changes": [{"path": "tests/test_todo_cli.py", "action": "write", "content": TEST_CODE}],
                "commands": [{"cmd": "python -m unittest discover -s tests", "purpose": "运行所有测试"}],
                "issues": [],
                "confidence": 0.88,
            })

        if key == "reviewer":
            return dumps({
                "summary": "代码结构清晰，基础异常处理和测试已覆盖。",
                "file_changes": [],
                "commands": [],
                "issues": [],
                "confidence": 0.86,
            })

        if key == "fixer":
            return dumps({
                "summary": "未发现必须修复的问题。",
                "file_changes": [],
                "commands": [],
                "issues": [],
                "confidence": 0.8,
            })

        if key == "devops":
            return dumps({
                "summary": "补充 .gitignore 和本地运行说明。",
                "file_changes": [{
                    "path": ".gitignore",
                    "action": "write",
                    "content": "__pycache__/\n*.pyc\n.madev/*.sqlite3\n.todo.json\n.pytest_cache/\n"
                }],
                "commands": [],
                "issues": [],
                "confidence": 0.87,
            })

        if key == "doc":
            return dumps({
                "summary": "生成 README。",
                "file_changes": [{"path": "README.md", "action": "write", "content": README_TEXT}],
                "commands": [],
                "issues": [],
                "confidence": 0.9,
            })

        return dumps({
            "summary": "mock noop",
            "file_changes": [],
            "commands": [],
            "issues": [],
            "confidence": 0.5
        })


def make_client(cfg: RunConfig) -> ModelClient:
    if cfg.provider == "mock":
        return MockClient()
    if cfg.provider == "openai_compatible":
        return OpenAICompatibleClient(cfg)
    raise ValueError(f"unknown provider: {cfg.provider}")


JSON_RULES = """
你必须只输出一个 JSON 对象，不要 Markdown，不要解释。格式：
{
  "summary": "你做了什么",
  "data": {},
  "file_changes": [
    {"path": "相对路径", "action": "write|append|delete", "content": "文件内容；delete 可为空"}
  ],
  "commands": [
    {"cmd": "python -m unittest discover -s tests", "purpose": "为什么运行"}
  ],
  "issues": ["风险或待修复问题"],
  "confidence": 0.0到1.0
}
路径必须是 workspace 内相对路径。不要输出会删除用户系统文件、联网下载、泄露密钥的命令。
"""


def agents() -> Dict[str, AgentSpec]:
    return {
        "pm": AgentSpec(
            "pm", "产品经理", "澄清目标、拆分需求、定义验收标准",
            "AGENT_KEY=pm\n你是产品经理。输出需求拆解、验收标准、任务板。" + JSON_RULES
        ),
        "architect": AgentSpec(
            "architect", "架构师", "设计模块、数据流、边界和技术方案",
            "AGENT_KEY=architect\n你是架构师。基于需求和现有文件给出架构，并可生成 ARCHITECTURE.md。" + JSON_RULES
        ),
        "developer": AgentSpec(
            "developer", "开发工程师", "实现核心功能和可运行代码",
            "AGENT_KEY=developer\n你是资深开发工程师。生成完整可运行代码，优先小步交付。" + JSON_RULES
        ),
        "tester": AgentSpec(
            "tester", "测试工程师", "编写并运行测试，定位失败",
            "AGENT_KEY=tester\n你是测试工程师。补充自动化测试并给出测试命令。" + JSON_RULES
        ),
        "reviewer": AgentSpec(
            "reviewer", "代码审查", "发现 bug、安全问题、可维护性问题",
            "AGENT_KEY=reviewer\n你是严格的代码审查者。根据文件和命令输出列出必须修复的问题。" + JSON_RULES
        ),
        "fixer": AgentSpec(
            "fixer", "修复工程师", "根据测试和审查反馈修复代码",
            "AGENT_KEY=fixer\n你是修复工程师。只做必要修复，保持测试通过。" + JSON_RULES
        ),
        "devops": AgentSpec(
            "devops", "DevOps", "补充运行脚本、配置和工程化文件",
            "AGENT_KEY=devops\n你是 DevOps。补充 .gitignore、运行脚本、CI 说明等。" + JSON_RULES
        ),
        "doc": AgentSpec(
            "doc", "文档工程师", "生成 README 和使用说明",
            "AGENT_KEY=doc\n你是文档工程师。生成清晰 README、安装、运行、测试说明。" + JSON_RULES
        ),
    }


class MultiAgentDev:
    def __init__(self, ws: Workspace, cfg: RunConfig, store: Store, client: ModelClient):
        self.ws = ws
        self.cfg = cfg
        self.store = store
        self.client = client
        self.runner = CommandRunner(ws, cfg)
        self.agents = agents()
        self.run_id = ""

    def context(self, requirement: str, extra: str = "") -> str:
        tree = self.ws.tree()
        chosen: List[str] = []

        for line in tree.splitlines()[:80]:
            path = line.strip()
            if path and not path.startswith("[") and not path.startswith("..."):
                if Path(path).suffix.lower() in {
                    ".py", ".js", ".ts", ".json", ".md", ".txt", ".toml", ".yaml", ".yml"
                }:
                    chosen.append(path)

        contents = []
        budget = self.cfg.max_context_chars

        for p in chosen[:20]:
            txt = self.ws.read(p)
            block = f"\n--- FILE: {p} ---\n{txt}\n"
            if len("".join(contents)) + len(block) > budget:
                break
            contents.append(block)

        return trunc(
            f"需求：\n{requirement}\n\n"
            f"文件树：\n{tree}\n\n"
            f"文件内容：\n{''.join(contents)}\n\n"
            f"额外上下文：\n{extra}",
            self.cfg.max_context_chars
        )

    def call_agent(self, key: str, requirement: str, instruction: str = "", extra: str = "") -> AgentResult:
        spec = self.agents[key]
        user = self.context(requirement, extra) + "\n\n当前任务：\n" + instruction
        messages = [
            {"role": "system", "content": spec.system},
            {"role": "user", "content": user}
        ]

        self.store.msg(self.run_id, key, "prompt", user)
        raw = self.client.chat(messages, temperature=spec.temperature)
        self.store.msg(self.run_id, key, "response", raw)

        obj = load_json_loose(raw)
        return AgentResult(
            agent=key,
            summary=str(obj.get("summary", "")),
            data=obj.get("data", {}) if isinstance(obj.get("data", {}), dict) else {"data": obj.get("data")},
            file_changes=[x for x in as_list(obj.get("file_changes")) if isinstance(x, dict)],
            commands=[x for x in as_list(obj.get("commands")) if isinstance(x, dict)],
            issues=[str(x) for x in as_list(obj.get("issues"))],
            confidence=float(obj.get("confidence", 0) or 0),
            raw_text=raw,
        )

    def apply_files(self, result: AgentResult) -> List[Dict[str, Any]]:
        applied = []

        for ch in result.file_changes:
            path = str(ch.get("path", "")).strip()
            action = str(ch.get("action", "write")).strip().lower()
            content = str(ch.get("content", ""))

            if not path:
                continue

            try:
                if action == "write":
                    diff = self.ws.write(path, content)
                elif action == "append":
                    diff = self.ws.append(path, content)
                elif action == "delete":
                    diff = self.ws.delete(path)
                else:
                    raise ValueError(f"unknown action: {action}")

                self.store.artifact(self.run_id, path, action, content)
                applied.append({
                    "path": path,
                    "action": action,
                    "ok": True,
                    "diff": trunc(diff, 4000)
                })
            except Exception as e:
                applied.append({
                    "path": path,
                    "action": action,
                    "ok": False,
                    "error": str(e)
                })

        return applied

    def run_commands(self, result: AgentResult) -> List[CommandResult]:
        out: List[CommandResult] = []

        if not self.cfg.auto_run:
            return out

        for c in result.commands:
            cmd = str(c.get("cmd", "")).strip()
            if not cmd:
                continue
            r = self.runner.run(cmd)
            self.store.command(self.run_id, r)
            out.append(r)

        return out

    def stage(self, key: str, requirement: str, instruction: str, extra: str = "") -> Dict[str, Any]:
        res = self.call_agent(key, requirement, instruction, extra)
        files = self.apply_files(res)
        cmds = self.run_commands(res)

        return {
            "agent": key,
            "summary": res.summary,
            "issues": res.issues,
            "confidence": res.confidence,
            "files": files,
            "commands": [asdict(x) for x in cmds]
        }

    def dev_parallel(self, requirement: str, jobs: List[str]) -> List[Dict[str, Any]]:
        if self.cfg.max_parallel_devs <= 1:
            return [self.stage("developer", requirement, j) for j in jobs]

        lock = threading.Lock()

        def work(j: str) -> Dict[str, Any]:
            # 写文件仍然串行，避免多个开发 Agent 同时覆盖同一文件。
            with lock:
                return self.stage("developer", requirement, j)

        with ThreadPoolExecutor(max_workers=min(len(jobs), self.cfg.max_parallel_devs)) as pool:
            futures = [pool.submit(work, j) for j in jobs]
            return [f.result() for f in as_completed(futures)]

    def summarize_commands(self, stages: List[Dict[str, Any]]) -> str:
        parts = []

        for st in stages:
            for c in st.get("commands", []):
                parts.append(
                    f"$ {c['cmd']}\n"
                    f"exit={c['exit_code']} ok={c['ok']}\n"
                    f"stdout:\n{c['stdout']}\n"
                    f"stderr:\n{c['stderr']}"
                )

        return "\n\n".join(parts) or "无命令输出"

    def run(self, requirement: str) -> Dict[str, Any]:
        self.run_id = sid("run")
        self.store.start_run(self.run_id, requirement, self.cfg)

        report: Dict[str, Any] = {
            "run_id": self.run_id,
            "requirement": requirement,
            "started_at": now(),
            "stages": []
        }

        status = "success"

        try:
            self.ws.snapshot(f".madev/snapshots/{self.run_id}_before")

            plan = self.stage("pm", requirement, "拆解需求，写入任务板。")
            report["stages"].append(plan)

            arch = self.stage("architect", requirement, "设计架构，生成架构文档。")
            report["stages"].append(arch)

            devs = self.dev_parallel(requirement, [
                "实现核心业务代码和入口。",
                "补充必要辅助模块。"
            ])
            report["stages"].extend(devs)

            devops = self.stage("devops", requirement, "补充工程化配置。")
            report["stages"].append(devops)

            for i in range(1, self.cfg.max_rounds + 1):
                tester = self.stage(
                    "tester",
                    requirement,
                    f"第 {i} 轮：补充/运行测试。",
                    self.summarize_commands(report["stages"])
                )
                report["stages"].append(tester)

                reviewer = self.stage(
                    "reviewer",
                    requirement,
                    f"第 {i} 轮：审查代码和测试结果。",
                    self.summarize_commands(report["stages"])
                )
                report["stages"].append(reviewer)

                failed_cmd = any(not c.get("ok") for c in tester.get("commands", []))
                issues = tester.get("issues") or reviewer.get("issues")

                if not failed_cmd and not issues:
                    break

                fixer = self.stage(
                    "fixer",
                    requirement,
                    f"第 {i} 轮：修复失败测试和审查问题。",
                    self.summarize_commands(report["stages"])
                )
                report["stages"].append(fixer)

            doc = self.stage("doc", requirement, "生成最终 README 和使用说明。")
            report["stages"].append(doc)

            report["finished_at"] = now()
            report["status"] = status

            self.ws.write(f".madev/reports/{self.run_id}.json", dumps(report))
            self.store.artifact(self.run_id, f".madev/reports/{self.run_id}.json", "write", dumps(report))
            self.store.finish_run(self.run_id, status)

            return report

        except Exception as e:
            status = "failed"
            report["status"] = status
            report["error"] = str(e)
            report["traceback"] = traceback.format_exc()

            try:
                self.ws.write(f".madev/reports/{self.run_id}.failed.json", dumps(report))
            except Exception:
                pass

            self.store.finish_run(self.run_id, status)
            return report


def load_config(ws: Workspace) -> RunConfig:
    cfg = RunConfig.from_env()
    path = ws.root / ".madev" / "config.json"

    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            for k, v in data.items():
                if hasattr(cfg, k):
                    setattr(cfg, k, v)
        except Exception as e:
            print(f"warning: cannot load config: {e}", file=sys.stderr)

    env = RunConfig.from_env()

    for k, env_name in {
        "provider": "MADEV_PROVIDER",
        "model": "MADEV_MODEL",
        "base_url": "MADEV_BASE_URL",
        "api_key_env": "MADEV_API_KEY_ENV",
    }.items():
        if os.getenv(env_name):
            setattr(cfg, k, getattr(env, k))

    return cfg


def cmd_init(args: argparse.Namespace) -> None:
    cfg = RunConfig.from_env()
    ws = Workspace(Path(args.workspace), cfg.ignored_dirs, cfg.max_file_read_chars)

    (ws.root / ".madev" / "reports").mkdir(parents=True, exist_ok=True)
    (ws.root / ".madev" / "snapshots").mkdir(parents=True, exist_ok=True)

    config_file = ws.root / ".madev" / "config.json"

    if args.force or not config_file.exists():
        ws.write(".madev/config.json", dumps(asdict(cfg)))

    roles = "# Agents\n\n" + "\n".join([
        f"- **{a.name}** `{k}`：{a.goal}" for k, a in agents().items()
    ]) + "\n"

    ws.write(".madev/AGENTS.md", roles)
    Store(ws.root / ".madev" / "madev.sqlite3")

    print(f"初始化完成：{ws.root}")


def cmd_run(args: argparse.Namespace) -> None:
    pre = RunConfig.from_env()
    ws = Workspace(Path(args.workspace), pre.ignored_dirs, pre.max_file_read_chars)
    (ws.root / ".madev").mkdir(parents=True, exist_ok=True)

    cfg = load_config(ws)

    if args.provider:
        cfg.provider = args.provider
    if args.model:
        cfg.model = args.model
    if args.max_rounds is not None:
        cfg.max_rounds = args.max_rounds
    if args.no_auto_run:
        cfg.auto_run = False

    req = args.requirement or " ".join(args.requirement_parts)

    if not req.strip():
        raise SystemExit("请提供需求：-r '...' 或直接写在 run 后面")

    store = Store(ws.root / ".madev" / "madev.sqlite3")
    system = MultiAgentDev(ws, cfg, store, make_client(cfg))
    report = system.run(req)

    print(dumps(report))
    print(f"\n报告目录：{ws.root / '.madev' / 'reports'}")


def cmd_inspect(args: argparse.Namespace) -> None:
    cfg = RunConfig.from_env()
    ws = Workspace(Path(args.workspace), cfg.ignored_dirs, cfg.max_file_read_chars)
    store = Store(ws.root / ".madev" / "madev.sqlite3")

    if args.run_id:
        print(dumps(store.details(args.run_id)))
        return

    rows = store.latest(args.limit)

    if not rows:
        print("没有历史运行。")
        return

    for r in rows:
        print(
            f"{r['run_id']} | {r['status']} | "
            f"{r['started_at']} -> {r['finished_at']} | "
            f"{r['requirement'][:80]}"
        )


def cmd_agents(args: argparse.Namespace) -> None:
    for k, a in agents().items():
        print(f"{k}: {a.name}\n  目标：{a.goal}\n")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="单文件多 Agent 协同开发自动化系统")
    sub = p.add_subparsers(dest="cmd", required=True)

    p0 = sub.add_parser("init", help="初始化 workspace")
    p0.add_argument("-w", "--workspace", default=".")
    p0.add_argument("--force", action="store_true")
    p0.set_defaults(func=cmd_init)

    p1 = sub.add_parser("run", help="运行多 Agent 开发流程")
    p1.add_argument("-w", "--workspace", default=".")
    p1.add_argument("-r", "--requirement")
    p1.add_argument("requirement_parts", nargs="*")
    p1.add_argument("--provider", choices=["mock", "openai_compatible"])
    p1.add_argument("--model")
    p1.add_argument("--max-rounds", type=int)
    p1.add_argument("--no-auto-run", action="store_true")
    p1.set_defaults(func=cmd_run)

    p2 = sub.add_parser("inspect", help="查看历史运行")
    p2.add_argument("-w", "--workspace", default=".")
    p2.add_argument("--run-id")
    p2.add_argument("--limit", type=int, default=10)
    p2.set_defaults(func=cmd_inspect)

    p3 = sub.add_parser("agents", help="列出 Agent")
    p3.set_defaults(func=cmd_agents)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        args.func(args)
        return 0
    except KeyboardInterrupt:
        print("已中断", file=sys.stderr)
        return 130
    except Exception as e:
        print(f"错误：{e}", file=sys.stderr)
        if os.getenv("MADEV_DEBUG"):
            traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())