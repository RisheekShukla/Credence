"""Endpoint tests for /documents/chunk, plus an /extract contract regression."""

from fastapi.testclient import TestClient
from httpx import Response

from tests.pdf_builders import (
    blank_page,
    build_pdf,
    scanned_page,
    sectioned_page,
    text_page,
)

RULES = "Refunds are allowed within thirty days. " * 6
EXCEPTIONS = "Sale items are excluded. " * 4


def post(client: TestClient, path: str, data: bytes, **params: int) -> Response:
    return client.post(
        path, params=params, files={"file": ("doc.pdf", data, "application/pdf")}
    )


def test_extract_response_contract_is_unchanged(client: TestClient) -> None:
    pdf = build_pdf(
        text_page("Chapter 1", fontsize=28),
        blank_page(),
        text_page("Hello world. This paragraph is long enough to count as body text."),
    )

    response = post(client, "/documents/extract", pdf)

    assert response.status_code == 200
    assert response.json() == {
        "filename": "doc.pdf",
        "page_count": 3,
        "pages": [
            {"page_number": 1, "text": "Chapter 1", "needs_ocr": False},
            {"page_number": 2, "text": "", "needs_ocr": True},
            {
                "page_number": 3,
                "text": "Hello world. This paragraph is long enough to count as body text.",
                "needs_ocr": False,
            },
        ],
    }


def test_chunks_are_traceable_to_extracted_page_text(client: TestClient) -> None:
    pdf = build_pdf(
        sectioned_page(("Refund Policy", 20), (RULES, 11)),
        sectioned_page(("Exceptions", 20), (EXCEPTIONS, 11)),
    )
    page_texts = {
        p["page_number"]: p["text"]
        for p in post(client, "/documents/extract", pdf).json()["pages"]
    }

    response = post(client, "/documents/chunk", pdf, max_chars=200, overlap_chars=40)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["config"] == {"max_chars": 200, "overlap_chars": 40}
    assert body["skipped_pages"] == []
    chunks = body["chunks"]
    assert [c["chunk_id"] for c in chunks] == [f"c{i:04d}" for i in range(1, len(chunks) + 1)]
    for chunk in chunks:
        assert len(chunk["text"]) <= 200
        rebuilt = ""
        for seg in chunk["segments"]:
            if seg["kind"] == "source":
                piece = page_texts[seg["page_number"]][seg["start"] : seg["end"]]
            else:
                piece = seg["text"]
                assert piece in {" ", "\n"}
            assert chunk["text"][seg["chunk_start"] : seg["chunk_end"]] == piece
            rebuilt += piece
        assert rebuilt == chunk["text"]

    paths = [[h["text"] for h in c["heuristic_headings"]] for c in chunks]
    assert paths[0] == ["Refund Policy"] and paths[-1] == ["Exceptions"]
    assert all(h["method"] == "font_size" for c in chunks for h in c["heuristic_headings"])


def test_chunk_endpoint_reports_skipped_pages(client: TestClient) -> None:
    pdf = build_pdf(text_page(RULES), blank_page(), scanned_page())

    body = post(client, "/documents/chunk", pdf).json()

    assert body["page_count"] == 3
    assert body["skipped_pages"] == [
        {"page_number": 2, "reason": "no_extractable_text", "needs_ocr": True},
        {"page_number": 3, "reason": "no_extractable_text", "needs_ocr": True},
    ]
    assert {c["page_start"] for c in body["chunks"]} == {1}


def test_chunk_endpoint_rejects_invalid_config(client: TestClient) -> None:
    response = post(
        client, "/documents/chunk", build_pdf(text_page(RULES)), max_chars=100, overlap_chars=80
    )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_chunking_config"


def test_chunk_endpoint_shares_upload_validation(client: TestClient) -> None:
    response = client.post(
        "/documents/chunk", files={"file": ("notes.txt", b"hello", "text/plain")}
    )

    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_file_type"
