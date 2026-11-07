"""Local HTTP API: query the index and answer questions over HTTP.

Endpoints (GET with a query string, or POST with a JSON body):
    GET  /health                       -> {"status": "ok"}
    GET  /search?query=...&k=5         -> SearchResponse
    POST /search {"query": ..., "k": 5}
    GET  /answer?query=...&k=5         -> AnswerResponse
    POST /answer {"query": ..., "k": 5}

Errors come back as {"error": ...} with a matching status code, and
never stop the server.
"""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

from pydantic import BaseModel, ValidationError

from src.generation.generator import AnswerGenerator, GenerationError
from src.models import AnswerResponse, SearchRequest, SearchResponse
from src.retrieval.store import IndexLoadError
from src.service import RagService

MAX_BODY_BYTES = 64 * 1024


class ApiError(Exception):
    """An error reported to the client with an HTTP status code."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


class RagServer(HTTPServer):
    """HTTP server holding the service and model shared by all requests.

    Requests are handled one at a time: the model is loaded once and
    would not run faster with two answers generated together on a CPU.
    """

    def __init__(self, address: tuple[str, int], service: RagService,
                 generator: AnswerGenerator) -> None:
        super().__init__(address, RagHandler)
        self.service = service
        self.generator = generator


class RagHandler(BaseHTTPRequestHandler):
    """Turn HTTP requests into RagService calls and JSON replies."""

    server: RagServer

    def do_GET(self) -> None:
        """Handle a GET request (parameters in the query string)."""
        self._dispatch(self._query_params)

    def do_POST(self) -> None:
        """Handle a POST request (parameters in a JSON body)."""
        self._dispatch(self._json_body)

    def _dispatch(self, read_params: Callable[[], dict[str, Any]]) -> None:
        """Route a request and send the JSON reply or error."""
        try:
            route = urlparse(self.path).path.rstrip("/") or "/"
            if route == "/health":
                self._send(200, {"status": "ok"})
                return
            if route not in ("/search", "/answer"):
                raise ApiError(404, f"unknown endpoint {route}, use "
                                    "/health, /search or /answer")
            request = SearchRequest.model_validate(read_params())
            reply: BaseModel
            if route == "/search":
                reply = self._search(request)
            else:
                reply = self._answer(request)
            self._send(200, reply.model_dump())
        except ApiError as e:
            self._send(e.status, {"error": str(e)})
        except ValidationError as e:
            self._send(422, {"error": "invalid request",
                             "details": e.errors(include_url=False,
                                                 include_input=False,
                                                 include_context=False)})
        except IndexLoadError as e:
            self._send(503, {"error": str(e)})
        except GenerationError as e:
            self._send(500, {"error": str(e)})
        except Exception as e:  # one bad request must not stop the server
            self._send(500, {"error": f"internal error: {e}"})

    def _query_params(self) -> dict[str, Any]:
        """Read the parameters of a GET request (last value wins)."""
        query = parse_qs(urlparse(self.path).query)
        return {name: values[-1] for name, values in query.items()}

    def _json_body(self) -> dict[str, Any]:
        """Read and parse the JSON object sent in a POST request.

        Raises:
            ApiError: If the body is too large, not JSON or not an object.
        """
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            raise ApiError(400, "invalid Content-Length") from None
        if length > MAX_BODY_BYTES:
            raise ApiError(413, f"body larger than {MAX_BODY_BYTES} bytes")
        try:
            data = json.loads(self.rfile.read(length) or b"{}")
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise ApiError(400, "body is not valid JSON") from None
        if not isinstance(data, dict):
            raise ApiError(400, "body must be a JSON object")
        return data

    def _search(self, request: SearchRequest) -> SearchResponse:
        """Retrieve the top-k sources for the query."""
        service = self.server.service
        sources = service.search(request.query, request.k)
        service.save_cache()
        return SearchResponse(query=request.query, k=request.k,
                              retrieved_sources=sources)

    def _answer(self, request: SearchRequest) -> AnswerResponse:
        """Retrieve the top-k sources and answer from them."""
        sources, answer = self.server.service.answer(
            request.query, request.k, self.server.generator)
        return AnswerResponse(query=request.query, k=request.k,
                              retrieved_sources=sources, answer=answer)

    def _send(self, status: int, payload: dict[str, Any]) -> None:
        """Send a JSON reply; a client that left early is ignored."""
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type",
                             "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass


def serve(host: str, port: int, service: RagService,
          generator: AnswerGenerator) -> None:
    """Run the API until Ctrl+C.

    Raises:
        OSError: If the address cannot be bound (e.g. port in use).
    """
    with RagServer((host, port), service, generator) as server:
        print(f"Serving the RAG API on http://{host}:{server.server_port} "
              "(Ctrl+C to stop)", flush=True)
        print("Endpoints: GET /health, GET|POST /search, GET|POST /answer",
              flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nServer stopped.")
