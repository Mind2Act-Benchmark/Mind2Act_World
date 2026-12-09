"""HTTP transport. GET /healthz, GET /v1/spec, POST /v1/step."""
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading

from .protocol import BadRequest, MAX_BODY, parse_body
from .service import Conflict


def make_server(service, token, host, port, log=lambda text: None, journal=lambda kind, data: None):
    """The HTTP server of one episode.

    One server, one episode, one agent: the first address to present the token claims it. At most
    16 requests are served at once, each on a socket that times out after 30 s, so slow or silent
    peers cannot hold a thread. What a handler raises never reaches the agent, only the log. A
    dropped connection is left alone: the agent can resend the same request_id.

    Every request that carries the token and is refused (400 or 409) is journalled as "rejected",
    so the actions an agent sent and the ones refused can both be counted afterwards.
    """
    if len(token) < 24:
        raise ValueError("token must have at least 24 characters")
    expected = ("Bearer " + token).encode()
    slots = threading.BoundedSemaphore(16)
    agent = {}

    class Handler(BaseHTTPRequestHandler):
        server_version, sys_version = "mind2act", ""
        protocol_version = "HTTP/1.1"
        timeout = 30

        def log_message(self, *args):
            pass

        def _send(self, code, value):
            raw = json.dumps(value, allow_nan=False).encode()
            self.close_connection = True
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _error(self, code, kind, message):
            self._send(code, {"ok": False, "error": kind, "message": message})

        def _reject(self, code, kind, message):
            journal("rejected", {"path": self.path, "status": code, "error": kind, "message": message[:200],
                                 "source": self.client_address[0]})
            self._error(code, kind, message)

        def _run(self, handle):
            if not slots.acquire(blocking=False):
                return self._error(503, "overloaded", "too many open requests")
            try:
                given = self.headers.get("Authorization", "").encode("latin-1", "replace")
                if not hmac.compare_digest(given, expected):
                    return self._error(401, "unauthorized", "missing or wrong token")
                if agent.setdefault("address", self.client_address[0]) != self.client_address[0]:
                    return self._reject(409, "taken", "this server already belongs to another agent")
                try:
                    reply = handle()
                except BadRequest as error:
                    return self._reject(400, "bad_request", str(error))
                except Conflict as error:
                    return self._reject(409, error.code, str(error))
                except Exception as error:
                    log(f"internal error: {type(error).__name__}: {error}")
                    return self._error(500, "internal", "server error")
                self._send(200, reply)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass
            finally:
                slots.release()

        def do_GET(self):
            if self.path == "/healthz":
                ready = service.ready()
                return self._send(200 if ready else 503, {"ready": ready})
            if self.path != "/v1/spec":
                return self._error(404, "not_found", "unknown path")
            self._run(service.spec)

        def do_POST(self):
            if self.path != "/v1/step":
                return self._error(404, "not_found", "unknown path")
            self._run(lambda: service.step(self._body()))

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
