"""The retrieval playground is served by FastAPI, hidden from the API schema,
answers only the loopback peer, and only ever calls the existing public
endpoints. Everything it shows is rendered as text, never as HTML."""

import json
import re
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app
from tests.fake_embedding import fake_model

ROOT = Path(__file__).resolve().parent.parent
PLAYGROUND_PATHS = ("/playground", "/playground/eval-queries", "/playground/static/playground.js")


def test_playground_page_and_assets_are_served(client: TestClient) -> None:
    page = client.get("/playground")
    assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
    assert "Retrieval Playground" in page.text
    assert client.get("/playground/static/playground.js").status_code == 200
    assert client.get("/playground/static/playground.css").status_code == 200
    assert client.get("/playground/static/missing.js").status_code == 404


def test_eval_queries_are_the_labelled_dataset(client: TestClient) -> None:
    served = client.get("/playground/eval-queries").json()
    on_disk = json.loads((ROOT / "data/synthetic/eval/queries.json").read_text(encoding="utf-8"))

    assert served == on_disk and len(served["queries"]) == 36


def test_playground_is_not_part_of_the_api_schema(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]

    assert not any(p.startswith("/playground") for p in paths)
    assert "/retrieval/search" in paths  # the API itself is untouched


def test_playground_answers_404_to_non_loopback_peers() -> None:
    """Hiding from OpenAPI is not access control; the peer address check is."""
    app = create_app(model_loader=lambda: fake_model(max_tokens=512)[0], database=None, elasticsearch=None)
    for peer in [("10.0.0.7", 4000), ("192.168.1.20", 4000), ("testclient", 50000)]:
        with TestClient(app, client=peer) as remote:
            for path in PLAYGROUND_PATHS:
                response = remote.get(path)
                assert response.status_code == 404, (peer, path)
                assert response.json()["error"]["code"] == "not_found"
            assert remote.get("/embeddings/model").status_code == 200  # the API itself is unaffected
    with TestClient(app, client=("::1", 4000)) as ipv6_loopback:
        assert ipv6_loopback.get("/playground").status_code == 200


def test_playground_only_calls_existing_endpoints() -> None:
    js = (ROOT / "app/static/playground/playground.js").read_text(encoding="utf-8")
    called = {"/embeddings/model", "/documents?limit=200", "/playground/eval-queries", "/retrieval/search", "/retrieval/keyword", "/retrieval/hybrid", "/retrieval/rerank", "/rag/answer", "/rag/status"}

    for url in called:
        assert url in js
    assert "document_ids = []" not in js and "never send []" in js


def test_playground_renders_api_data_as_text_not_html() -> None:
    """No HTML-interpreting sink receives data: innerHTML is only ever assigned
    the empty string (to clear a container); values go through textContent."""
    js = (ROOT / "app/static/playground/playground.js").read_text(encoding="utf-8")

    for sink in ("insertAdjacentHTML", "outerHTML", "document.write", "srcdoc", "eval(", "new Function"):
        assert sink not in js, sink
    inner_html_uses = re.findall(r"innerHTML\s*=\s*([^;]+);", js)
    assert inner_html_uses and all(use.strip() == '""' for use in inner_html_uses), inner_html_uses
    assert "textContent" in js
