from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from tests.fake_embedding import fake_model


@pytest.fixture
def client() -> Iterator[TestClient]:
    """App with an in-memory fake embedding model: offline, no torch. The fake
    has the real model's 512-token limit so default chunking configs are valid,
    but an 8-dimensional output and a ~40-word vocabulary."""
    with TestClient(create_app(model_loader=lambda: fake_model(max_tokens=512)[0])) as test_client:
        yield test_client
