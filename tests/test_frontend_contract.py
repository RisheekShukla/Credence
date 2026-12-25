"""The showcase frontend (frontend/) talks to the existing API only. Every endpoint it calls
must exist in the service's OpenAPI with the same method, the request shapes it builds stay
inside those contracts, and API data is never rendered as HTML."""

import re
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "frontend/src"
CALL = re.compile(r'call(?:<[^>]*>)?\(\s*"(GET|POST)",\s*"(/[^"]+)"')


def frontend_calls() -> set[tuple[str, str]]:
    text = (SRC / "api/endpoints.ts").read_text(encoding="utf-8")
    return {(m.group(1), m.group(2)) for m in CALL.finditer(text)}


def test_every_frontend_call_exists_in_openapi(client: TestClient) -> None:
    calls = frontend_calls()
    assert len(calls) == 9, calls
    paths = client.get("/openapi.json").json()["paths"]
    for method, path in sorted(calls):
        assert path in paths, path
        assert method.lower() in paths[path], (method, path)


def test_assessment_creation_attests_synthetic_data() -> None:
    text = (SRC / "api/endpoints.ts").read_text(encoding="utf-8")
    assert "synthetic_data: true" in text


def test_no_html_sinks_in_frontend_sources() -> None:
    sinks = re.compile(r"dangerouslySetInnerHTML|\.innerHTML\s*=|outerHTML|insertAdjacentHTML|document\.write|\beval\(|new Function\(")
    offenders = [
        str(p.relative_to(ROOT))
        for p in SRC.rglob("*")
        if p.suffix in {".ts", ".tsx"} and sinks.search(p.read_text(encoding="utf-8"))
    ]
    assert offenders == []


def test_fetch_happens_only_in_the_api_client() -> None:
    users = [
        str(p.relative_to(SRC)).replace("\\", "/")
        for p in SRC.rglob("*")
        if p.suffix in {".ts", ".tsx"} and ".test." not in p.name and re.search(r"\bfetch\(", p.read_text(encoding="utf-8"))
    ]
    # data.ts loads only static files copied from the repo (case PDFs, recorded responses).
    assert sorted(users) == ["api/client.ts", "data.ts"], users
