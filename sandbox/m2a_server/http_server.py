"""HTTP transport for the Mind2Act normal-RGB device API.

GET  /healthz
GET  /spec
GET  /devices.tar.gz
GET  /camera/{head,left_wrist,right_wrist}
GET  /robot/state
POST /robot/trajectory
POST /robot/joints  (only when --allow-joints is enabled)
"""
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading

from .protocol import BadRequest, CAMERAS, MAX_BODY, parse_body
from .service import Conflict


def make_server(service, token, host, port, log=lambda text: None, journal=lambda kind, data: None,
                *, bind_agent_ip=True):
    """The HTTP server of one episode.

    One server, one episode, one agent: by default the first address to present the token claims it
    (set bind_agent_ip=False behind NAT or multi-IP proxies). At most 16 requests are served at once,
    each on a socket with a 30 s timeout. Every authenticated request refused with 400 or 409 is
    journalled as "rejected".
    """
    if len(token) < 24:
        raise ValueError("token must have at least 24 characters")
    expected = ("Bearer " + token).encode()
    slots = threading.BoundedSemaphore(16)
    agent = {}
    camera_paths = {f"/camera/{name}": name for name in CAMERAS}

    class Handler(BaseHTTPRequestHandler):
        server_version, sys_version = "mind2act", ""
        protocol_version = "HTTP/1.1"
        timeout = 30

        def log_message(self, *args):
            pass

        def _send_bytes(self, code, raw, content_type):
            self.close_connection = True
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _send_json(self, code, value):
            raw = json.dumps(value, allow_nan=False).encode()
            self._send_bytes(code, raw, "application/json")

        def _error(self, code, kind, message, **extra):
            self._send_json(code, {"ok": False, "error": kind, "message": message, **extra})

        def _reject(self, code, kind, message, **extra):
            journal("rejected", {"path": self.path, "status": code, "error": kind,
                                 "message": message[:200], "source": self.client_address[0]})
            self._error(code, kind, message, **extra)

        def _run(self, handle, *, binary=False, raw_typed=False):
            if not slots.acquire(blocking=False):
                return self._error(503, "overloaded", "too many open requests")
            try:
                given = self.headers.get("Authorization", "").encode("latin-1", "replace")
                if not hmac.compare_digest(given, expected):
                    return self._error(401, "unauthorized", "missing or wrong token")
                if bind_agent_ip and agent.setdefault("address", self.client_address[0]) != self.client_address[0]:
                    return self._reject(409, "taken", "this server already belongs to another agent")
                try:
                    reply = handle()
                except BadRequest as error:
                    return self._reject(400, "bad_request", str(error))
                except Conflict as error:
                    extra = {"done": True} if error.done else {}
                    return self._reject(409, error.code, str(error), **extra)
                except Exception as error:
                    log(f"internal error: {type(error).__name__}: {error}")
                    return self._error(500, "internal", "server error")
                if raw_typed:
                    raw, content_type = reply
                    self._send_bytes(200, raw, content_type)
                elif binary:
                    self._send_bytes(200, reply, "image/png")
                else:
                    self._send_json(200, reply)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass
            finally:
                slots.release()

        def do_GET(self):
            if self.path == "/healthz":
                ready = service.ready()
                return self._send_json(200 if ready else 503, {"ready": ready})
            if self.path == "/spec":
                return self._run(service.spec)
            if self.path == "/devices.tar.gz":
                return self._run(service.devices_archive, raw_typed=True)
            if self.path == "/robot/state":
                return self._run(service.state)
            cam = camera_paths.get(self.path)
            if cam is not None:
                return self._run(lambda: service.camera(cam), binary=True)
            return self._error(404, "not_found", "unknown path")

        def do_POST(self):
            if self.path == "/robot/trajectory":
                return self._run(lambda: service.trajectory(self._body()))
            if self.path == "/robot/joints":
                return self._run(lambda: service.joints(self._body()))
            return self._error(404, "not_found", "unknown path")

        def _body(self):
            if self.headers.get("Transfer-Encoding"):
                raise BadRequest("send Content-Length, not a chunked body")
            length = self.headers.get("Content-Length", "")
            if not (length.isascii() and length.isdigit()) or not 0 < int(length) <= MAX_BODY:
                raise BadRequest(f"body must be 1 to {MAX_BODY} bytes")
            raw = self.rfile.read(int(length))
            if len(raw) != int(length):
                raise BadRequest("body is shorter than Content-Length")
            return parse_body(raw)

    class Server(ThreadingHTTPServer):
        daemon_threads = True
        request_queue_size = 32

        def handle_error(self, request, client_address):
            log("connection error")

    return Server((host, port), Handler)
