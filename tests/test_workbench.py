"""The Credence Workbench is a static page under the playground's static mount: served by
FastAPI, answered only to the loopback peer, hidden from the API schema. It calls only
existing endpoints with their existing methods, renders API data as text (never HTML), and
carries no data of its own (everything it shows comes from real API responses)."""

import re
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app
from tests.fake_embedding import fake_model

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "app/static/playground/workbench"
BASE = "/playground/static/workbench"
CALLS = {
    ("GET", "/financial/status"),
    ("POST", "/financial/salary-slip/extract"),
    ("POST", "/financial/bank-statement/extract"),
    ("POST", "/financial/salary-credit-match"),
    ("POST", "/agent/assess"),
}


def js() -> str:
    return (STATIC / "workbench.js").read_text(encoding="utf-8")


def test_workbench_page_and_assets_are_served(client: TestClient) -> None:
    page = client.get(f"{BASE}/index.html")
    assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
    assert "<title>Credence Workbench</title>" in page.text
    assert 'src="workbench.js"' in page.text and 'href="workbench.css"' in page.text
    assert client.get(f"{BASE}/workbench.js").status_code == 200
    assert client.get(f"{BASE}/workbench.css").status_code == 200


def test_workbench_answers_404_to_non_loopback_peers() -> None:
    app = create_app(model_loader=lambda: fake_model(max_tokens=512)[0], database=None, elasticsearch=None)
    with TestClient(app, client=("10.0.0.7", 4000)) as remote:
        for asset in ("index.html", "workbench.js", "workbench.css"):
            assert remote.get(f"{BASE}/{asset}").status_code == 404, asset


def test_workbench_calls_only_existing_endpoints_with_their_methods(client: TestClient) -> None:
    source = js()
    called = set(re.findall(r'request\("(GET|POST)",\s*"(/[^"]+)"', source))
    called |= {("POST", u) for u in re.findall(r'"(/financial/(?:salary-slip|bank-statement)/extract)"', source)}
    assert called == CALLS, called
    paths = client.get("/openapi.json").json()["paths"]
    for method, path in CALLS:
        assert method.lower() in paths.get(path, {}), (method, path)
    assert not any(p.startswith("/playground") for p in paths), "the page stays out of the API schema"


def test_workbench_renders_api_data_as_text_not_html() -> None:
    source = js()
    for sink in ("insertAdjacentHTML", "outerHTML", "document.write", "srcdoc", "eval(", "new Function", "DOMParser"):
        assert sink not in source, sink
    inner_html_uses = re.findall(r"innerHTML\s*=\s*([^;]+);", source)
    assert inner_html_uses and all(use.strip() == '""' for use in inner_html_uses), inner_html_uses
    assert "textContent" in source


def test_workbench_carries_no_data_of_its_own() -> None:
    """No mock data: no names, amounts or dates from the synthetic fixtures, no canned responses."""
    source = js() + (STATIC / "index.html").read_text(encoding="utf-8")
    for fragment in ("Priya", "Meridian", "Raman", "provisional_match\":", "evidence\": ["):
        assert fragment not in source, fragment
    assert not re.search(r"\b\d{1,3}(?:,\d{2,3})*\.\d{2}\b|\b\d{4,}\.\d{2}\b", source), "a monetary amount is hardcoded"
    assert not re.search(r"\b20\d\d-\d\d-\d\d\b", source), "a date is hardcoded"
