"""MCP connection: an AI searches this ontology, opens the evidence, and proposes knowledge.

    logosai-ontology mcp                 # stdio server (JSON-RPC, one message per line)

Rules this file keeps:
  * There is no tool that approves, rejects or deletes. A proposal waits until a person runs
    `logosai-ontology review <project>`.
  * "Nothing found", "server not running" and "embedding model missing" are three different answers.
  * stdout carries protocol only; everything else goes to stderr.

Standard library only: an AI client starts this process often, so it must start fast.

Environment:
  ONTOLOGY_URL         use this existing server (never started for you)
  ONTOLOGY_PORT        otherwise: port of your own local server, started when needed (default 9276)
  ONTOLOGY_DATA_DIR    where that local server keeps its data (default ~/.logosai/ontology)
  ONTOLOGY_EMBEDDING_MODEL  search model: multilingual (default for a new folder), english, korean, or a model name
  ONTOLOGY_PROJECTS    comma-separated projects this connection may touch (default: all)
  ONTOLOGY_READ_ONLY   1 = no saving, no proposing
"""
import http.client
import importlib.util
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import quote, urlencode

from ..embedding_models import FALLBACK, NEW_FOLDER, full_name

PROTOCOLS = ("2025-06-18", "2025-03-26", "2024-11-05")
PREFIX = "/api/v1/ontology"
INSTALL = 'pip install "logosai-ontology[server,embeddings]"'
START_WAIT = 90          # 첫 기동은 import 만으로 수십 초가 걸릴 수 있다
CALL_TIMEOUT = 600       # 첫 검색은 임베딩 모델을 내려받는다


class ApiError(Exception):
    """A request that did not produce an answer. The message says what to do."""


def _on(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


# ── our own local server ────────────────────────────────────────────────

def local_port() -> int:
    return int(os.environ.get("ONTOLOGY_PORT") or 9276)


def data_dir() -> Path:
    return Path(os.environ.get("ONTOLOGY_DATA_DIR") or Path.home() / ".logosai" / "ontology").expanduser()


def _pid_file() -> Path:
    return data_dir() / f"server-{local_port()}.pid"


def answering(port: int) -> int:
    """Process id of the ontology server that listens there, 0 if none. Another program there is an error."""
    pid = 0
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            health = json.loads(r.read())
            service, pid = health.get("service"), health.get("pid", -1)
    except urllib.error.HTTPError:
        service = "another program"
    except (OSError, http.client.HTTPException):
        return 0
    except (ValueError, AttributeError):
        service = "another program"
    if service != "ontology-builder":
        raise ApiError(f"port {port} is used by another program. Set ONTOLOGY_PORT to a free port.")
    return pid


def server_command() -> List[str]:
    # 이 컴퓨터 안에서만 접속된다 — 서버에 로그인이 없다
    return [sys.executable, "-m", "uvicorn", "ontology.server.main:app", "--host", "127.0.0.1",
            "--port", str(local_port()), "--timeout-graceful-shutdown", "10"]


def check_installed(search: bool = False) -> None:
    needed = ["fastapi", "uvicorn"] + (["sentence_transformers"] if search else [])
    if not all(importlib.util.find_spec(name) for name in needed):
        raise ApiError(f"the ontology server is not fully installed. Run: {INSTALL}")


def embedding_model() -> str:
    """The search model of our own data folder. A choice is remembered there, because an MCP client
    starts us later without the variable. A folder filled before 2.1 keeps the model it was made with."""
    folder = data_dir()
    note = folder / "embedding_model.txt"
    chosen = full_name(os.environ.get("ONTOLOGY_EMBEDDING_MODEL", ""))
    remembered = note.read_text(encoding="utf-8").strip() if note.exists() else ""
    if not chosen and not remembered:
        filled = any(any(folder.glob(p)) for p in ("kg_*.json", "chunks_*.jsonl", "ontology.sqlite3"))
        chosen = FALLBACK if filled else NEW_FOLDER
    if chosen and chosen != remembered:
        folder.mkdir(parents=True, exist_ok=True)
        note.write_text(chosen + "\n", encoding="utf-8")
    return chosen or remembered


def server_env() -> Dict[str, str]:
    root = str(Path(__file__).resolve().parents[2])
    env = {**os.environ, "ONTOLOGY_DATA_DIR": str(data_dir()),
           "ONTOLOGY_EMBEDDING_MODEL": embedding_model()}
    if importlib.util.find_spec("ontology") and "site-packages" not in root:      # 소스에서 바로 쓸 때
        env["PYTHONPATH"] = os.pathsep.join(p for p in (root, env.get("PYTHONPATH", "")) if p)
    return env


def ensure_local_server() -> str:
    """Return the URL of our own server; start it if it is not running."""
    port = local_port()
    if answering(port):
        return f"http://127.0.0.1:{port}"
    check_installed()
    folder = data_dir()
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / "server.log"
    print(f"starting the ontology server on 127.0.0.1:{port}, data in {folder}", file=sys.stderr)
    with open(log, "ab") as sink:
        process = subprocess.Popen(server_command(), stdin=subprocess.DEVNULL, stdout=sink, stderr=sink,
                                   env=server_env(), cwd=str(folder), start_new_session=True)
    deadline = time.monotonic() + START_WAIT
    while time.monotonic() < deadline:
        up = answering(port)
        if up == process.pid:
            _pid_file().write_text(str(process.pid), encoding="utf-8")
            return f"http://127.0.0.1:{port}"
        if up:
            return f"http://127.0.0.1:{port}"            # 동시에 뜬 다른 연결의 서버
        if process.poll() is not None:
            time.sleep(1)                       # 동시에 뜬 다른 연결이 먼저 띄웠을 수 있다
            if answering(port):
                return f"http://127.0.0.1:{port}"
            break
        time.sleep(0.3)
    raise ApiError(f"the ontology server did not start. See {log}")


def stop_local_server() -> str:
    """Stop the server that ensure_local_server() started. Never touches any other process."""
    port, pid_file = local_port(), _pid_file()
    running = answering(port)
    if not running:
        pid_file.unlink(missing_ok=True)
        return f"no server on port {port}"
    if not pid_file.exists() or pid_file.read_text(encoding="utf-8").strip() != str(running):
        raise ApiError(f"the server on port {port} was not started by this command, so it is left running")
    os.kill(running, signal.SIGTERM)
    deadline = time.monotonic() + 40
    while time.monotonic() < deadline:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                pid_file.unlink(missing_ok=True)
                return f"stopped (port {port})"
        time.sleep(0.2)
    raise ApiError(f"the server on port {port} is still finishing its work; try again")


class HttpApi:
    """Calls the REST API. (method, path, params, body) → decoded JSON, or ApiError."""

    def __init__(self) -> None:
        self.base: Optional[str] = None

    def _base(self) -> str:
        named = os.environ.get("ONTOLOGY_URL", "").strip().rstrip("/")
        return named or ensure_local_server()

    def __call__(self, method: str, path: str, params: Optional[Dict[str, Any]] = None,
                 body: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self.base = self.base or self._base()
        url = self.base + (path if path == "/health" else PREFIX + path)
        if params:
            url += "?" + urlencode(params)
        request = urllib.request.Request(
            url, method=method, headers={"Content-Type": "application/json"},
            data=None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8"))
        try:
            with urllib.request.urlopen(request, timeout=CALL_TIMEOUT) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as e:
            raise ApiError(_explain(e)) from None
        except (OSError, http.client.HTTPException) as e:
            base, self.base = self.base, None                    # 다음 호출이 서버를 다시 찾는다
            hint = "Check ONTOLOGY_URL." if os.environ.get("ONTOLOGY_URL") else "Try again."
            raise ApiError(f"no answer from the ontology server at {base} ({e}). {hint}") from None


def _explain(error: urllib.error.HTTPError) -> str:
    try:
        detail = json.loads(error.read()).get("detail")
    except (ValueError, AttributeError):
        detail = None
    if isinstance(detail, dict):
        if detail.get("error") == "namespace_not_found":
            return f"there is no project '{detail.get('namespace')}'. ontology_projects lists the existing ones."
        detail = json.dumps(detail, ensure_ascii=False)
    return f"the server refused ({error.code}): {detail or error.reason}"


# ── tools ───────────────────────────────────────────────────────────────

def _schema(required: List[str], **properties: Any) -> Dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}


def _s(description: str) -> Dict[str, str]:
    return {"type": "string", "description": description}


PROJECT = _s("Project name: letters, digits, _ and -")
QUOTE = _s("Exact words copied from that passage")
READS = {"readOnlyHint": True, "openWorldHint": False}
ADDS = {"readOnlyHint": False, "destructiveHint": False, "openWorldHint": False}

TOOLS: List[Dict[str, Any]] = [
    {"name": "ontology_projects", "annotations": READS,
     "description": "List projects. With a project name: its documents, node types and relation names. "
                    "Look here before proposing, and reuse the names that exist.",
     "inputSchema": _schema([], project=PROJECT)},
    {"name": "ontology_search", "annotations": READS,
     "description": "Find stored passages that answer a question. Each result carries its file, position and "
                    "passage id. The nearest passages come back even when none of them answers, so judge them; "
                    "answer from the passages, name the file, and say so if they do not answer.",
     "inputSchema": _schema(["project", "question"], project=PROJECT, question=_s("A question or a phrase"),
                            top_k={"type": "integer", "minimum": 1, "maximum": 20, "default": 5},
                            source=_s("Only search this document"))},
    {"name": "ontology_read", "annotations": READS,
     "description": "Open one passage in full by its id, or one node ('Type:Name') with its passages.",
     "inputSchema": _schema(["project", "id"], project=PROJECT, id=_s("Passage id or node id"))},
    {"name": "ontology_related", "annotations": READS,
     "description": "Nodes connected to a node, with the sentence each relation rests on when one is recorded.",
     "inputSchema": _schema(["project", "node"], project=PROJECT, node=_s("Node id, 'Type:Name'"))},
    {"name": "ontology_save_text", "annotations": ADDS,
     "description": "Save a text as a document so it can be searched and quoted. It is stored at once and marked as "
                    "saved by an AI. Save only what the user asked to keep, word for word. Never save secrets.",
     "inputSchema": _schema(["project", "source", "text"], project=PROJECT,
                            source=_s("Document name shown with results, e.g. contract-2026.md"), text=_s("The text"),
                            create_project={"type": "boolean", "default": False,
                                            "description": "Create the project if it does not exist"},
                            replace={"type": "boolean", "default": False,
                                     "description": "Replace a document of the same name. Ask the user first"})},
    {"name": "ontology_propose", "annotations": ADDS,
     "description": "Propose nodes and relations. Each needs a passage id and an exact quote from it. Proposals are "
                    "not knowledge yet: they wait until a person approves them. Do not state them as confirmed.",
     "inputSchema": _schema(
         ["project"], project=PROJECT,
         nodes={"type": "array", "maxItems": 100, "items": _schema(
             ["type", "name", "chunk_id", "quote"], type=_s("Kind of thing, e.g. Supplier"), name=_s("Its name"),
             chunk_id=_s("Passage id"), quote=QUOTE, definition=_s("One sentence, only if the passage says it"))},
         relations={"type": "array", "maxItems": 100, "items": _schema(
             ["subject", "predicate", "object", "chunk_id", "quote"], subject=_s("Node id, 'Type:Name'"),
             predicate=_s("e.g. supplies"), object=_s("Node id, 'Type:Name'"), chunk_id=_s("Passage id"),
             quote=QUOTE)})},
    {"name": "ontology_waiting", "annotations": READS,
     "description": "List proposals that wait for a person.",
     "inputSchema": _schema(["project"], project=PROJECT)},
]
WRITES = {"ontology_save_text", "ontology_propose"}


class McpServer:
    def __init__(self, api: Callable[..., Dict[str, Any]], projects: Optional[List[str]] = None,
                 read_only: bool = False) -> None:
        self.api, self.projects = api, projects or None
        self.tools = [t for t in TOOLS if not (read_only and t["name"] in WRITES)]

    # protocol

    def handle(self, message: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        rid, method, params = message.get("id"), message.get("method"), message.get("params") or {}
        if rid is None:
            return None
        if method == "initialize":
            asked = params.get("protocolVersion")
            from .cli import guide_text, version
            return _ok(rid, {"protocolVersion": asked if asked in PROTOCOLS else PROTOCOLS[0],
                             "capabilities": {"tools": {}}, "instructions": guide_text(short=True),
                             "serverInfo": {"name": "logosai-ontology", "version": version()}})
        if method == "ping":
            return _ok(rid, {})
        if method == "tools/list":
            return _ok(rid, {"tools": self.tools})
        if method == "tools/call":
            return self._call(rid, params.get("name"), params.get("arguments") or {})
        return _err(rid, -32601, f"unknown method: {method}")

    def _call(self, rid: Any, name: Any, args: Dict[str, Any]) -> Dict[str, Any]:
        tool = next((t for t in self.tools if t["name"] == name), None)
        if tool is None:
            return _err(rid, -32602, f"unknown tool: {name}")
        try:
            self._check(tool["inputSchema"], args)
            text, bad = getattr(self, "_" + name)(**args), False
        except ApiError as e:
            text, bad = str(e), True
        except Exception as e:                    # 연결은 살아 있어야 한다. 원인은 답과 stderr 에 남긴다
            print(f"{name} failed: {type(e).__name__}: {e}", file=sys.stderr)
            text, bad = f"{name} failed: {type(e).__name__}: {e}", True
        return _ok(rid, {"content": [{"type": "text", "text": text}], "isError": bad})

    def _check(self, schema: Dict[str, Any], args: Dict[str, Any]) -> None:
        kinds = {"string": str, "integer": int, "boolean": bool, "array": list}
        for key, value in args.items():
            spec = schema["properties"].get(key)
            if spec is None:
                raise ApiError(f"unknown argument: {key}")
            if not isinstance(value, kinds[spec["type"]]) or (spec["type"] == "integer" and isinstance(value, bool)):
                raise ApiError(f"{key} must be of type {spec['type']}")
        for key in schema["required"]:
            if not args.get(key) or not str(args[key]).strip():
                raise ApiError(f"{key} is required")
        project = args.get("project")
        if project is not None:
            if not re.fullmatch(r"[A-Za-z0-9_\-]+", project):
                raise ApiError("project may contain only letters, digits, _ and -")
            if self.projects and project not in self.projects:
                raise ApiError(f"this connection may only use: {', '.join(self.projects)}")

    # tools — 각 함수는 사람이 읽는 글 하나를 돌려준다

    def _ontology_projects(self, project: str = "") -> str:
        if project:
            docs = self.api("GET", f"/graphs/{project}/documents").get("documents") or []
            schema = self.api("GET", f"/graphs/{project}/schema")
            lines = [f"Documents in {project}: {len(docs)}"]
            lines += [f"- {d['source']} ({d['chunks']} passages)" for d in docs[:100]]
            for title, key, field in (("Node types", "classes", "type"), ("Relations", "predicates", "predicate")):
                found = [str(c.get(field)) for c in schema.get(key) or [] if c.get(field)]
                lines.append(f"{title}: {', '.join(found[:100]) or 'none yet'}")
            return "\n".join(lines)
        names = [n["namespace"] for n in self.api("GET", "/namespaces").get("namespaces") or []]
        names = [n for n in names if not self.projects or n in self.projects]
        return "Projects:\n" + "\n".join(f"- {n}" for n in names) if names else \
            "No projects yet. ontology_save_text with create_project=true makes the first one."

    def _ontology_search(self, project: str, question: str, top_k: int = 5, source: str = "") -> str:
        params = {"query": question, "top_k": max(1, min(20, top_k)), **({"source": source} if source else {})}
        found = self.api("GET", f"/graphs/{project}/retrieve", params=params)
        hits = found.get("hits") or []
        if not hits and any(d.startswith("embedder") for d in self.api("GET", "/health").get("degraded") or []):
            raise ApiError(f"search is off: the embedding model could not be loaded. Run: {INSTALL} "
                           "and restart with `logosai-ontology stop`.")
        text = "\n\n".join(_passage(h, i) for i, h in enumerate(hits, 1)) or f"No passage matched in '{project}'."
        pending = found.get("index_pending")
        return text + (f"\n\n({pending} nodes are still being indexed, so results may be incomplete.)" if pending else "")

    def _ontology_read(self, project: str, id: str) -> str:
        if ":" not in id:
            return _passage(self.api("GET", f"/graphs/{project}/chunks/{quote(id, safe='')}"), full=True)
        node = self.api("GET", f"/graphs/{project}/node", params={"id": id})
        chunks = self.api("GET", f"/graphs/{project}/node/chunks", params={"node_id": id}).get("chunks") or []
        definition = (node.get("attrs") or {}).get("definition")
        return "\n\n".join([id + (f"\n{definition}" if definition else "")] +
                           ([_passage(c, i) for i, c in enumerate(chunks[:10], 1)] or ["No passage is linked to it."]))

    def _ontology_related(self, project: str, node: str) -> str:
        found = self.api("GET", f"/graphs/{project}/neighbors", params={"node_id": node, "evidence": "true"})
        state = {n["id"]: "confirmed by a person" if n.get("review") == "confirmed" else "not reviewed"
                 for n in found.get("nodes") or []}
        lines = [f"{node} ({state.get(node, 'not reviewed')})"]
        for link in found.get("links") or []:
            a, b = link["source"], link["target"]
            other = b if a == node else a
            lines.append(f"- {a} -{link.get('predicate', '')}-> {b} [{other}: {state.get(other, 'not reviewed')}]")
            passage = link.get("source_chunk")
            if passage:
                lines.append(f"  evidence: {_cut(passage['text'], 300)} ({passage['source']}, id: {passage['id']})")
        if len(lines) == 1:
            lines.append("No relations.")
        if found.get("truncated"):
            lines.append("(more relations exist than are shown)")
        return "\n".join(lines)

    def _ontology_save_text(self, project: str, source: str, text: str, create_project: bool = False,
                            replace: bool = False) -> str:
        if create_project:
            try:
                self.api("POST", "/admin/projects", body={"name": project})
            except ApiError as e:
                if "(409)" not in str(e):
                    raise
        saved = self.api("POST", f"/graphs/{project}/documents/text", body={
            "source": source, "text": text, "replace": replace, "origin": "ai", "actor": "mcp"})
        ids = saved.get("chunk_ids") or []
        return "\n".join([f"Saved '{source}' in {project} as {saved.get('chunks')} passage(s)."] +
                         [f"id: {i}" for i in ids[:50]] +
                         (["(more passages exist; find them with ontology_search)"] if len(ids) > 50 else []))

    def _ontology_propose(self, project: str, nodes: Optional[list] = None, relations: Optional[list] = None) -> str:
        if not nodes and not relations:
            raise ApiError("give nodes, relations or both")
        if any(not isinstance(item, dict) for item in (nodes or []) + (relations or [])):
            raise ApiError("nodes and relations must be lists of objects")
        out = self.api("POST", f"/graphs/{project}/proposals",
                       body={"nodes": nodes or [], "relations": relations or [], "actor": "mcp"})
        lines = []
        if out.get("accepted"):
            lines.append("Waiting for a person:")
            for a in out["accepted"]:
                near = a.get("similar_to")
                lines.append(f"- {a['id']} {a['label']}" + (f" (looks like {', '.join(near)})" if near else ""))
            lines.append(f"Tell the user to run this in a terminal: logosai-ontology review {project}")
        if out.get("refused"):
            lines.append("Refused:")
            lines += [f"- {r['label']}: {WHY.get(r['reason'], r['reason'])}"
                      + (f" ({r['detail']})" if r.get("detail") else "") for r in out["refused"]]
        return "\n".join(lines)

    def _ontology_waiting(self, project: str) -> str:
        items = self.api("GET", f"/graphs/{project}/proposals").get("items") or []
        return "\n".join(proposal_line(i) for i in items) or f"Nothing waits for review in '{project}'."


WHY = {
    "quote_not_found": "the quote is not in that passage word for word",
    "chunk_not_found": "there is no passage with that id",
    "rejected_before": "a person rejected this before",
    "already_exists": "already in the ontology",
    "node_not_found": "one end is unknown",
    "node_not_approved": "approve its two nodes first",
    "not_waiting": "it is no longer waiting",
}


def proposal_label(item: Dict[str, Any]) -> str:
    return item["node_id"] if item["kind"] == "node" else \
        f"{item['subject']} -{item['predicate']}-> {item['object']}"


def proposal_line(item: Dict[str, Any]) -> str:
    lines = [f"{item['id']}  {proposal_label(item)}", f"    \"{_cut(item['quote'], 400)}\" ({item['source']})"]
    if item.get("definition"):
        lines.append(f"    definition written by the AI: {_cut(item['definition'], 300)}")
    if item.get("similar_to"):
        lines.append(f"    looks like: {', '.join(item['similar_to'])}")
    return "\n".join(lines)


def _cut(text: str, limit: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[:limit] + " …"


def _passage(hit: Dict[str, Any], number: int = 0, full: bool = False) -> str:
    where = f"{hit.get('source')} {hit.get('char_start')}-{hit.get('char_end')}"
    if hit.get("section"):
        where += f", {hit['section']}"
    notes = [f"id: {hit.get('chunk_id')}"]
    if hit.get("matched_via"):
        notes.append("found through " + ", ".join(hit["matched_via"][:5]))
    if (hit.get("meta") or {}).get("origin") == "ai":
        notes.append("saved by an AI")
    body = hit.get("text") or ""
    if not full and len(body) > 1500:
        body = body[:1500] + " … (ontology_read shows the rest)"
    return f"{f'[{number}] ' if number else ''}{where}\n{body}\n({'; '.join(notes)})"


def _ok(rid: Any, result: Any) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": rid, "result": result}


def _err(rid: Any, code: int, text: str) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": text}}


def serve() -> int:
    projects = [p.strip() for p in os.environ.get("ONTOLOGY_PROJECTS", "").split(",") if p.strip()]
    server = McpServer(HttpApi(), projects=projects, read_only=_on("ONTOLOGY_READ_ONLY"))
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            message = json.loads(line)
            reply = server.handle(message) if isinstance(message, dict) else _err(None, -32600, "invalid request")
        except ValueError:
            reply = _err(None, -32700, "not valid JSON")
        if reply is not None:
            sys.stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    return 0
