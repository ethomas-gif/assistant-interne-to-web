from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from utils.mistral import CallerCredentials, install_caller_credentials

from api.assistant_service import AssistantAnswer, ConnectorSignInRequiredError
from api.routers.api.assistant import chat as chat_module
from conftest import build_app


@pytest.fixture(autouse=True)
def clean_caller() -> Iterator[None]:
    install_caller_credentials(None)
    yield
    install_caller_credentials(None)


@pytest.fixture
def client() -> TestClient:
    return TestClient(build_app())


def install_test_caller() -> None:
    install_caller_credentials(lambda: CallerCredentials(server_url="https://gateway.test/proxy", token="caller-token"))


def test_the_chat_route_refuses_a_request_without_a_caller(client: TestClient) -> None:
    response = client.post("/api/assistant/chat", json={"message": "Question"})

    assert response.status_code == 401
    assert response.json()["detail"]["code"] == "session_expired"


def test_the_chat_route_returns_the_answer_and_sources(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_test_caller()

    async def fake_ask(question: str, session_id: str | None, credentials: CallerCredentials) -> AssistantAnswer:
        assert question == "Question"
        assert session_id is None
        assert credentials.token == "caller-token"
        return AssistantAnswer(answer="Réponse", sources=("Drive, janvier 2026",), session_id="session-1")

    monkeypatch.setattr(chat_module, "ask_assistant", fake_ask)
    response = client.post("/api/assistant/chat", json={"message": "Question"})

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Réponse",
        "sources": ["Drive, janvier 2026"],
        "session_id": "session-1",
    }


def test_the_chat_route_maps_connector_sign_in_to_a_conflict(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_test_caller()

    async def fake_ask(question: str, session_id: str | None, credentials: CallerCredentials) -> AssistantAnswer:
        raise ConnectorSignInRequiredError(("Google Drive",))

    monkeypatch.setattr(chat_module, "ask_assistant", fake_ask)
    response = client.post("/api/assistant/chat", json={"message": "Question"})

    assert response.status_code == 409
    assert response.json()["detail"] == {
        "code": "connector_sign_in_required",
        "message": "Connectez les sources Google demandées dans Mistral Studio, puis relancez votre question.",
        "connectors": ["Google Drive"],
    }


def test_the_chat_route_rejects_a_blank_message(client: TestClient) -> None:
    install_test_caller()

    response = client.post("/api/assistant/chat", json={"message": "   "})

    assert response.status_code == 422
