"""Dependency-free, read-mostly collaborative mapping dashboard.

ROS stays in the runner: providers return snapshots and encoded camera images.
Commands are token protected, same-origin, and accepted only from loopback.
"""
from __future__ import annotations

import ipaddress
import json
import math
from pathlib import Path
import re
import secrets
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit
from collab_shared_ids import MAX_VISIBLE_SHARED_IDS, SHARED_ID_PATTERN


class QueryUnavailable(RuntimeError):
    """A read-only query cannot currently produce a trustworthy result."""


_STATIC = {"/": ("index.html", "text/html; charset=utf-8"),
           "/inspect": ("inspect.html", "text/html; charset=utf-8"),
           "/inspect.css": ("inspect.css", "text/css; charset=utf-8"),
           "/inspect.js": ("inspect.js", "text/javascript; charset=utf-8"),
           "/inspect-search.js": ("inspect-search.js", "text/javascript; charset=utf-8"),
           "/inspect-graph.js": ("inspect-graph.js", "text/javascript; charset=utf-8"),
           "/inspect-groups.js": ("inspect-groups.js", "text/javascript; charset=utf-8"),
           "/inspection-cloud.js": ("inspection-cloud.js", "text/javascript; charset=utf-8"),
           "/index.html": ("index.html", "text/html; charset=utf-8"),
           "/app.js": ("app.js", "text/javascript; charset=utf-8"),
           "/text-query.js": ("text-query.js", "text/javascript; charset=utf-8"),
           "/scene-overlay.js": ("scene-overlay.js", "text/javascript; charset=utf-8"),
           "/styles.css": ("styles.css", "text/css; charset=utf-8")}
_VIEWS = frozenset(("rgb", "sam", "segments", "entities", "local_objects", "shared_entity", "dino", "dino_similarity", "clip", "depth"))
_COMMANDS = frozenset(("anchor", "clear_anchor", "accept_constraint", "reject_constraint", "set_shadow_mode", "accept_entity_link", "unlink_entities", "save", "prepare_storage", "confirm_storage"))
_ROBOT = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
# All three identifiers are opaque store hashes, never filesystem paths.
_IDENTITY = re.compile(r"/api/identity/([0-9a-f]{20})(?:/([0-9a-f]{20})/([0-9a-f]{20})\.jpg)?")


def _loopback(host):
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


def _json_default(value):
    # NumPy data can occur in provider snapshots; avoid a mandatory dependency.
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Not JSON serializable: {type(value).__name__}")


class CollaborativeDashboard:
    """HTTP view over a backend; providers must be thread-safe and bounded.

    start() is nonblocking. port=0 selects an available port (useful in tests).
    Bind non-loopback explicitly only when remote read-only viewing is wanted.
    """

    def __init__(self, state_provider, command_handler, image_provider=None,
                 host="127.0.0.1", port=8766, *, identity_provider=None, witness_provider=None,
                 scene_graph_provider=None, text_query_provider=None, scene_overlay_provider=None,
                 replay_image_provider=None):
        self.state_provider = state_provider
        self.inspection = None  # Only the local, recorded experiment viewer installs this.
        self.command_handler = command_handler
        self.image_provider = image_provider
        self.replay_image_provider = replay_image_provider
        self.identity_provider = identity_provider
        self.witness_provider = witness_provider
        self.scene_graph_provider = scene_graph_provider
        self.scene_overlay_provider = scene_overlay_provider
        self.text_query_provider = text_query_provider
        self.host, self.port = str(host), int(port)
        self._server = None
        self._thread = None
        self._token = secrets.token_urlsafe(32)
        self._static_root = Path(__file__).with_name("collab_dashboard")

    @property
    def url(self):
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"http://{host}:{self.port}"

    def start(self):
        if self._server is not None:
            return self
        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def setup(self):
                super().setup()
                self.connection.settimeout(10)

            def handle(self):
                try:
                    super().handle()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError):
                    self.close_connection = True

            def log_message(self, *_args):
                pass

            def _host_valid(self):
                try:
                    hostname = urlsplit("http://" + self.headers.get("Host", "")).hostname
                except ValueError:
                    return False
                return hostname in {"localhost", "127.0.0.1", "::1", owner.host}

            def _reply(self, status, payload, content_type="application/json; charset=utf-8", *, image_age=None, identity_revision=None,
                       visible_ids=None, truncated_ids=False, capture=None, ownership_kind=None):
                if not isinstance(payload, bytes):
                    payload = json.dumps(payload, default=_json_default, allow_nan=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(payload)))
                if capture is not None:
                    self.send_header("X-CrossMaps-Capture", capture)
                    if ownership_kind in ("capture_owners_v1", "sparse_recorded_support"):
                        self.send_header("X-CrossMaps-Ownership-Kind", ownership_kind)
                if image_age is not None:
                    self.send_header("X-CrossMaps-Image-Age-S", f"{image_age:.3f}")
                if identity_revision is not None:
                    self.send_header("X-CrossMaps-Identity-Revision", identity_revision)
                if visible_ids is not None:
                    self.send_header("X-CrossMaps-Visible-Shared-Ids", json.dumps(visible_ids, separators=(",", ":")))
                    self.send_header("X-CrossMaps-Visible-Shared-Ids-Truncated", "1" if truncated_ids else "0")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob:; style-src 'self'; script-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self):
                if not self._host_valid():
                    self._reply(403, {"ok": False, "error": "Unrecognized dashboard host"})
                    return
                parsed = urlsplit(self.path)
                try:
                    if parsed.path in _STATIC:
                        name, mime = _STATIC[parsed.path]
                        self._reply(200, (owner._static_root / name).read_bytes(), mime)
                    elif parsed.path.startswith("/api/inspect/"):
                        if owner.inspection is None or not _loopback(self.client_address[0]):
                            self._reply(404, {"error":"No experiment loaded"})
                            return
                        if parsed.path == "/api/inspect/session":
                            # Same local session as /api/state, without downloading a map.
                            self._reply(200, {"_dashboard": {"command_token": owner._token}})
                            return
                        try:
                            body, mime = owner.inspection(parsed.path)
                        except (KeyError, ValueError, OSError, IndexError):
                            self._reply(404, {"error":"Unknown scene or incomplete replay. Check the original files."})
                            return
                        self._reply(200, body, mime)
                    elif parsed.path == "/api/state":
                        state = dict(owner.state_provider())
                        local = _loopback(self.client_address[0])
                        if local and owner.inspection is not None:
                            state["inspection_available"] = True
                        state["_dashboard"] = {"commands_enabled": local,
                                               "command_token": owner._token if local else None}
                        self._reply(200, state)
                    elif parsed.path in ("/api/scene-graph","/api/scene-overlay"):
                        provider=owner.scene_graph_provider if parsed.path=="/api/scene-graph" else owner.scene_overlay_provider
                        graph = provider() if provider else None
                        if graph is None:
                            self._reply(503, {"ok": False, "error": "Graph unavailable or map changed; refresh to retry."})
                        else:
                            self._reply(200, graph)
                    elif match := _IDENTITY.fullmatch(parsed.path):
                        link, member, frame = match.groups()
                        if member is None:
                            report = owner.identity_provider(link) if owner.identity_provider else None
                            if report is None:
                                self._reply(404, {"ok": False, "error": "Identity proposal not found"})
                            else:
                                self._reply(200, report)
                        else:
                            data = owner.witness_provider(link, member, frame) if owner.witness_provider else None
                            if data is None:
                                self._reply(404, {"ok": False, "error": "No measured image for this witness"})
                            elif not isinstance(data, bytes) or not 0 < len(data) <= 16 * 1024 * 1024:
                                raise ValueError("Invalid witness image provider result")
                            else:
                                self._reply(200, data, "image/jpeg")
                    elif parsed.path == "/api/image":
                        query = parse_qs(parsed.query, keep_blank_values=True, max_num_fields=8)
                        robot = query.get("robot", [""])[0]
                        view = query.get("view", ["rgb"])[0]
                        if not _ROBOT.fullmatch(robot) or view not in _VIEWS:
                            self._reply(400, {"ok": False, "error": "Invalid robot or camera view"})
                            return
                        capture = ownership_kind = None
                        if "capture" in query:
                            capture = query["capture"][0]
                            if len(query["capture"]) != 1 or not re.fullmatch(r"[0-9a-f]{20}", capture):
                                self._reply(400, {"ok": False, "error": "Invalid recorded capture"})
                                return
                            provider = owner.replay_image_provider
                            recorded = provider(robot, view, capture) if provider else None
                            result, ownership_kind = recorded if recorded else (None, None)
                        else:
                            result = owner.image_provider(robot, view) if owner.image_provider else None
                        if result is None:
                            self._reply(404, {"ok": False, "error": "No image received for this view"})
                            return
                        revision=None
                        visible,truncated=None,False
                        if view=="shared_entity":
                            if (len(result) not in (4,6) or not isinstance(result[3],str)
                                    or not re.fullmatch(r"[0-9a-f]{32}",result[3])):
                                raise ValueError("Missing or invalid shared identity revision")
                            revision=result[3]
                            if len(result)==6:
                                visible,truncated=result[4:]
                                if (not isinstance(visible,(tuple,list)) or len(visible)>MAX_VISIBLE_SHARED_IDS
                                        or not all(isinstance(v,str) and SHARED_ID_PATTERN.fullmatch(v) for v in visible)
                                        or len(set(visible))!=len(visible) or type(truncated) is not bool
                                        or (truncated and len(visible)!=MAX_VISIBLE_SHARED_IDS)):
                                    raise ValueError("Invalid visible shared identity metadata")
                            result=result[:3]
                        data, mime, *ages = result
                        age = ages[0] if ages else None
                        if len(ages) > 1 or (age is not None and
                                (type(age) not in (int, float) or not math.isfinite(age) or age < 0)):
                            raise ValueError("Invalid image receipt age")
                        if not isinstance(data, bytes) or len(data) > 16 * 1024 * 1024 or mime not in ("image/jpeg", "image/png", "image/webp"):
                            raise ValueError("Invalid image provider result")
                        self._reply(200, data, mime, image_age=age, identity_revision=revision,
                                    visible_ids=visible,truncated_ids=truncated,capture=capture,ownership_kind=ownership_kind)
                    else:
                        self._reply(404, {"ok": False, "error": "Not found"})
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    self.close_connection = True
                except Exception:
                    self._reply(500, {"ok": False, "error": "Dashboard provider failed; inspect runner logs"})

            def do_POST(self):
                path=urlsplit(self.path).path
                if path not in ("/api/command","/api/query","/api/inspect/query"):
                    self._reply(404, {"ok": False, "error": "Not found"})
                    return
                origin = self.headers.get("Origin")
                expected_origin = "http://" + self.headers.get("Host", "")
                if (not self._host_valid() or not _loopback(self.client_address[0])
                        or (origin is not None and origin != expected_origin)
                        or not secrets.compare_digest(self.headers.get("X-CrossMaps-Token", ""), owner._token)):
                    self._reply(403, {"ok": False, "error": "Commands require a local, same-origin dashboard session"})
                    return
                if self.headers.get_content_type() != "application/json" or self.headers.get("Transfer-Encoding"):
                    self._reply(415, {"ok": False, "error": "Use application/json with Content-Length"})
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if not 0 < length <= (65536 if path=="/api/command" else 2048):
                        self._reply(413, {"ok": False, "error": "Invalid request size"})
                        return
                    command = json.loads(self.rfile.read(length), parse_constant=lambda _s: (_ for _ in ()).throw(ValueError("Nonfinite JSON")))
                    if path == "/api/inspect/query":
                        if owner.inspection is None:
                            raise QueryUnavailable("No experiment loaded.")
                        self._reply(200, owner.inspection.query(command))
                        return
                    if path=="/api/query":
                        if owner.text_query_provider is None:raise QueryUnavailable("Text query is unavailable in this runner.")
                        self._reply(200, owner.text_query_provider(command))
                        return
                    if not isinstance(command, dict) or command.get("action") not in _COMMANDS:
                        raise ValueError("Unknown dashboard action")
                    result = owner.command_handler(command)
                    self._reply(200 if result.get("ok", True) else 400, result)
                except QueryUnavailable as exc:
                    self._reply(503, {"ok": False, "error": str(exc)[:250]})
                except (ValueError, TypeError, KeyError) as exc:
                    self._reply(400, {"ok": False, "error": str(exc)[:250]})
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    self.close_connection = True
                except Exception:
                    self._reply(500, {"ok": False, "error": "Command failed; inspect runner logs"})

        class Server(ThreadingHTTPServer):
            daemon_threads = True
            allow_reuse_address = True
            request_queue_size = 32

            def __init__(self, *args, **kwargs):
                self._slots = threading.BoundedSemaphore(16)
                super().__init__(*args, **kwargs)

            def process_request(self, request, client_address):
                if not self._slots.acquire(blocking=False):
                    self.shutdown_request(request)
                    return
                try:
                    super().process_request(request, client_address)
                except Exception:
                    self._slots.release()
                    raise

            def process_request_thread(self, request, client_address):
                try:
                    super().process_request_thread(request, client_address)
                finally:
                    self._slots.release()

        if ":" in self.host:
            Server.address_family = socket.AF_INET6
        self._server = Server((self.host, self.port), Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever,
                                        name="collaborative-dashboard", daemon=True)
        self._thread.start()
        return self

    def close(self):
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
            self._thread.join(timeout=3)
            self._thread = None
