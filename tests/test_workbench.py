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
    ("POST", "/agent/assessments"),
    ("GET", "/agent/assessments"),
    ("GET", "/agent/assessments/{assessment_id}"),
    ("POST", "/agent/assessments/{assessment_id}/review"),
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


# Every control the page had before the three-step redesign (2026-12-25) is still there.
CONTROLS = (
    "slip-file", "slip-extract", "slip-result", "statement-file", "statement-extract", "statement-result",
    "days-before", "days-after", "match-run", "match-result", "question", "agent-run", "agent-result",
    "synthetic-ok", "persistent-run", "assessments-refresh", "assessment-list", "assessment-detail", "status-line",
)


def html() -> str:
    return (STATIC / "index.html").read_text(encoding="utf-8")


def test_workbench_is_three_steps_and_keeps_every_control() -> None:
    page = html()
    assert re.findall(r'data-step="([a-z]+)"', page) == ["documents", "assessment", "review"]
    assert re.findall(r'data-step-link="([a-z]+)"', page) == ["documents", "assessment", "review"]
    for control in CONTROLS:
        assert page.count(f'id="{control}"') == 1, control
    for js_id in re.findall(r'\$\("#([a-z-]+)"\)', js()):
        assert f'id="{js_id}"' in page, f"workbench.js looks up #{js_id}, which the page lacks"


def test_workbench_has_simple_and_developer_views() -> None:
    page, source = html(), js()
    assert 'id="mode-simple"' in page and 'id="mode-dev"' in page
    # Endpoint labels are developer-only; technical details sit in folds the Developer view opens.
    assert re.findall(r'class="muted dev-only">(?:POST|GET) /', page)
    folds = re.findall(r'fold\("Technical details[^"]*", "dev"', source)
    assert len(folds) == 5, folds  # slip, statement, match, agent report, saved assessment
    assert 'querySelectorAll("details.fold.dev")' in source
    # Only the view choice is persisted in the browser, never documents or results.
    assert re.findall(r"localStorage\.setItem\(([^,]+),", source) == ["MODE_KEY"]


def test_workbench_raw_responses_and_trace_are_only_inside_technical_details() -> None:
    source = js()
    bodies = re.split(r"\n  (?:async )?function (\w+)\(", source)
    functions = dict(zip(bodies[1::2], bodies[2::2]))
    for name, body in functions.items():
        for call in re.findall(r"add\((\w+), (?:[^;]*, )?raw\(", body):
            # A *Details helper fills the technical-details box; elsewhere only the tech box or the evidence detail may hold raw JSON.
            assert name.endswith("Details") or call in ("tech", "detail"), (name, call)
    assert set(functions) >= {"renderSlipDetails", "renderStatementDetails", "renderMatchDetails"}
    assert 'add(tech, heading("Tool execution trace")' in functions["renderAgent"]
