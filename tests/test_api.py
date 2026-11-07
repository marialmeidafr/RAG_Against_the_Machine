import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterator

import pytest

from src.api import RagHandler, RagServer
from src.generation.context import SourceText
from src.generation.generator import AnswerGenerator, GenerationError
from src.retrieval.indexer import build_index
from src.service import RagService


class FakeGenerator(AnswerGenerator):
    """Answers instantly, or fails when the question says so."""

    def _generate(self, question: str, contexts: list[SourceText]) -> str:
        if "crash" in question:
            raise GenerationError("model exploded")
        return f"{len(contexts)} snippets"


@pytest.fixture
def server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch
           ) -> Iterator[str]:
    """Run the API on a free port; yield its base URL."""
    raw = tmp_path / "data" / "raw" / "repo"
    raw.mkdir(parents=True)
    (raw / "lora.py").write_text("def load_lora_adapter():\n    pass\n")
    monkeypatch.chdir(tmp_path)
    build_index(Path("data/raw"), Path("data/processed"), 2000)
    httpd = RagServer(("127.0.0.1", 0), RagService("data/processed"),
                      FakeGenerator())
    monkeypatch.setattr(RagHandler, "log_message", lambda *args: None)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()
    httpd.server_close()


def call(url: str, body: bytes | None = None) -> tuple[int, Any]:
    """Send a GET (or a POST when body is given); return status, JSON."""
    request = urllib.request.Request(url, data=body, method=(
        "POST" if body is not None else "GET"))
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_health(server: str) -> None:
    assert call(f"{server}/health") == (200, {"status": "ok"})


def test_search_get_and_post(server: str) -> None:
    status, reply = call(f"{server}/search?query=lora+adapter&k=1")
    assert status == 200 and reply["k"] == 1
    assert reply["retrieved_sources"][0]["file_path"].endswith("lora.py")
    status, posted = call(f"{server}/search",
                          b'{"query": "lora adapter", "k": 1}')
    assert (status, posted) == (200, reply)


def test_answer(server: str) -> None:
    status, reply = call(f"{server}/answer",
                         b'{"query": "load lora adapter"}')
    assert status == 200
    assert reply["answer"] == "1 snippets"
    assert reply["k"] == 10


@pytest.mark.parametrize("path, body, status", [
    ("/search?query=%20", None, 422),
    ("/search?query=x&k=0", None, 422),
    ("/search?query=x&k=abc", None, 422),
    ("/search", None, 422),
    ("/search", b"{oops", 400),
    ("/search", b"[1, 2]", 400),
    ("/nope", None, 404),
    ("/answer?query=crash", None, 500),
])
def test_errors_do_not_stop_the_server(
    server: str, path: str, body: bytes | None, status: int
) -> None:
    code, reply = call(f"{server}{path}", body)
    assert code == status and "error" in reply
    assert call(f"{server}/health")[0] == 200


def test_missing_index_is_503(tmp_path: Path) -> None:
    httpd = RagServer(("127.0.0.1", 0), RagService(tmp_path),
                      FakeGenerator())
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        code, reply = call(
            f"http://127.0.0.1:{httpd.server_port}/search?query=x")
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert code == 503 and "index" in reply["error"]


def test_cli_serve_without_index(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from src.cli import RagCLI
    RagCLI().serve(processed_dir=str(tmp_path))
    assert "no index" in capsys.readouterr().err


@pytest.mark.parametrize("kwargs", [{"port": 0}, {"port": 70000},
                                    {"host": ""}, {"cache": "no"}])
def test_cli_serve_bad_options(
    capsys: pytest.CaptureFixture[str], kwargs: dict[str, Any]
) -> None:
    from src.cli import RagCLI
    RagCLI().serve(**kwargs)
    assert "Error" in capsys.readouterr().err
