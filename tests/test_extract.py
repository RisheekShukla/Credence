from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from httpx import Response

from app.config import MAX_UPLOAD_BYTES
from tests.pdf_builders import blank_page, build_pdf, scanned_page, text_page

ENDPOINT = "/documents/extract"

PARAGRAPH = (
    "PyMuPDF extracts selectable text from born-digital documents. "
    "This paragraph is long enough to be considered real content."
)


def upload(
    client: TestClient,
    data: bytes,
    filename: str = "doc.pdf",
    content_type: str = "application/pdf",
) -> Response:
    return client.post(ENDPOINT, files={"file": (filename, data, content_type)})


def assert_error(response: Response, status: int, code: str) -> None:
    assert response.status_code == status, response.text
    assert response.json()["error"]["code"] == code


# --- Successful extraction ------------------------------------------------------


def test_normal_pdf_extracts_pages_in_order(client: TestClient) -> None:
    pdf = build_pdf(
        text_page(f"Page one. {PARAGRAPH}"),
        text_page(f"Page two. {PARAGRAPH}"),
        text_page(f"Page three. {PARAGRAPH}"),
    )

    response = upload(client, pdf, filename="report.pdf")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["filename"] == "report.pdf"
    assert body["page_count"] == 3
    assert [p["page_number"] for p in body["pages"]] == [1, 2, 3]
    for page, label in zip(body["pages"], ["one", "two", "three"]):
        assert page["text"].startswith(f"Page {label}.")
        assert "selectable text" in page["text"]
        assert page["needs_ocr"] is False


def test_short_heading_page_is_not_flagged_for_ocr(client: TestClient) -> None:
    pdf = build_pdf(text_page("Chapter 1", fontsize=28), text_page(PARAGRAPH))

    response = upload(client, pdf)

    assert response.status_code == 200, response.text
    heading, body_page = response.json()["pages"]
    assert heading == {"page_number": 1, "text": "Chapter 1", "needs_ocr": False}
    assert body_page["needs_ocr"] is False


def test_empty_and_scanned_pages_are_flagged_for_ocr(client: TestClient) -> None:
    pdf = build_pdf(
        text_page(PARAGRAPH),
        blank_page(),
        scanned_page(),
        text_page(PARAGRAPH),
    )

    response = upload(client, pdf)

    assert response.status_code == 200, response.text
    pages = response.json()["pages"]
    assert [p["page_number"] for p in pages] == [1, 2, 3, 4]
    assert [p["needs_ocr"] for p in pages] == [False, True, True, False]
    assert pages[1]["text"] == ""
    assert pages[2]["text"] == ""


# --- Rejected uploads -----------------------------------------------------------


@pytest.mark.parametrize(
    ("data", "filename", "content_type"),
    [
        (b"just some notes", "notes.txt", "text/plain"),
        (b"\x89PNG\r\n\x1a\n" + b"\x00" * 64, "image.pdf", "application/pdf"),
        (b"hello", "renamed.pdf", "application/octet-stream"),
    ],
    ids=["declared-text", "png-disguised-as-pdf", "octet-stream-not-pdf"],
)
def test_non_pdf_is_rejected(
    client: TestClient, data: bytes, filename: str, content_type: str
) -> None:
    response = upload(client, data, filename=filename, content_type=content_type)
    assert_error(response, 415, "unsupported_file_type")


@pytest.mark.parametrize(
    "data",
    [
        b"%PDF-1.7\n" + b"\x00garbage\xff" * 200,
        b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF",  # parses, zero pages
    ],
    ids=["garbage-body", "no-pages"],
)
def test_corrupted_pdf_is_rejected(client: TestClient, data: bytes) -> None:
    assert_error(upload(client, data), 422, "corrupted_pdf")


def test_encrypted_pdf_is_rejected(client: TestClient) -> None:
    pdf = build_pdf(text_page(PARAGRAPH), user_password="secret")
    assert_error(upload(client, pdf), 422, "encrypted_pdf")


def test_empty_file_is_rejected(client: TestClient) -> None:
    assert_error(upload(client, b""), 400, "empty_file")


def test_missing_file_field_is_validation_error(client: TestClient) -> None:
    assert client.post(ENDPOINT).status_code == 422


# --- Size limit -----------------------------------------------------------------


def oversized_pdf_bytes(size: int) -> bytes:
    return b"%PDF-1.7\n" + b"0" * (size - 9)


def test_file_exactly_at_limit_is_not_rejected_for_size(client: TestClient) -> None:
    # Passes the size gate, then fails as an invalid PDF -> proves the boundary.
    response = upload(client, oversized_pdf_bytes(MAX_UPLOAD_BYTES))
    assert_error(response, 422, "corrupted_pdf")


def test_file_one_byte_over_limit_is_rejected(client: TestClient) -> None:
    # Within multipart overhead allowance, so this hits the in-handler read cap.
    response = upload(client, oversized_pdf_bytes(MAX_UPLOAD_BYTES + 1))
    assert_error(response, 413, "file_too_large")


def test_request_with_large_content_length_is_rejected_early(
    client: TestClient,
) -> None:
    response = upload(client, oversized_pdf_bytes(MAX_UPLOAD_BYTES + 512 * 1024))
    assert_error(response, 413, "file_too_large")


def test_chunked_upload_is_cut_off_while_streaming(client: TestClient) -> None:
    """No Content-Length header: the middleware must count bytes as they arrive."""
    boundary = "testboundary"
    head = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="big.pdf"\r\n'
        "Content-Type: application/pdf\r\n\r\n%PDF-1.7\n"
    ).encode()
    chunk = b"0" * (1024 * 1024)

    def body() -> Iterator[bytes]:
        yield head
        for _ in range(12):  # 12 MB > limit
            yield chunk
        yield f"\r\n--{boundary}--\r\n".encode()

    response = client.post(
        ENDPOINT,
        content=body(),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    assert "content-length" not in {k.lower() for k in response.request.headers}
    assert_error(response, 413, "file_too_large")
