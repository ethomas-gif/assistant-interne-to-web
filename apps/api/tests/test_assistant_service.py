import asyncio

import httpx
import pytest
from mistralai import agents
from utils.mistral import CallerCredentials

from api import assistant_service as service

CREDENTIALS = CallerCredentials(server_url="https://gateway.test/proxy", token="caller-token")


def completed(text: str) -> agents.Completed:
    return agents.Completed(
        session_id="session-1",
        turn_id="turn-1",
        cursor="cursor-1",
        text=text,
        output=None,
    )


class FakeClient:
    instances: list["FakeClient"] = []

    def __init__(self, *, api_key: str, server_url: str) -> None:
        self.api_key = api_key
        self.server_url = server_url
        self.closed = False
        self.__class__.instances.append(self)

    async def __aenter__(self) -> "FakeClient":
        return self

    async def __aexit__(self, *args: object) -> None:
        self.closed = True


class FakeSession:
    def __init__(self, state: object) -> None:
        self.state = state
        self.questions: list[str] = []

    async def run(self, question: str, *, timeout: float) -> object:
        self.questions.append(question)
        self.timeout = timeout
        if isinstance(self.state, Exception):
            raise self.state
        return self.state


class FakeAgent:
    def __init__(self, state: object) -> None:
        self.fake_session = FakeSession(state)
        self.bound_session_id: str | None = None

    async def start_session(self) -> FakeSession:
        return self.fake_session

    def session(self, session_id: str) -> FakeSession:
        self.bound_session_id = session_id
        return self.fake_session


@pytest.fixture
def fake_agent(monkeypatch: pytest.MonkeyPatch) -> FakeAgent:
    FakeClient.instances.clear()
    holder: dict[str, FakeAgent] = {}

    def load_from(*, agent_name: str, client: FakeClient) -> FakeAgent:
        assert agent_name == service.AGENT_NAME
        assert client is FakeClient.instances[-1]
        return holder["agent"]

    monkeypatch.setattr(service.agents, "Client", FakeClient)
    monkeypatch.setattr(service.agents.Agent, "load_from", load_from)
    agent = FakeAgent(completed("Réponse"))
    holder["agent"] = agent
    return agent


def test_the_agent_is_called_with_the_callers_credentials(fake_agent: FakeAgent) -> None:
    fake_agent.fake_session.state = completed("Réponse\n\nSources :\n- Drive — conditions du challenge, janvier 2026")

    result = asyncio.run(service.ask_assistant("Question", None, CREDENTIALS))

    client = FakeClient.instances[-1]
    assert client.api_key == "caller-token"
    assert client.server_url == "https://gateway.test/proxy"
    assert client.closed is True
    assert result.answer == "Réponse"
    assert result.sources == ("Drive — conditions du challenge, janvier 2026",)
    assert result.session_id == "session-1"


def test_an_existing_browser_session_is_reused(fake_agent: FakeAgent) -> None:
    asyncio.run(service.ask_assistant("Question", "session-from-browser", CREDENTIALS))

    assert fake_agent.bound_session_id == "session-from-browser"


def test_a_connector_sign_in_is_returned_without_answering_the_callback(fake_agent: FakeAgent) -> None:
    callback = agents.OpenSignIn(
        id="callback-1",
        session_id="session-1",
        turn_id="turn-1",
        kind="sign_in",
        title=None,
        requests=(agents.SignInRequest(source="connector", id="google_drive_mcp", name="Google Drive"),),
    )
    fake_agent.fake_session.state = agents.Blocked(
        session_id="session-1",
        turn_id="turn-1",
        cursor="cursor-1",
        text=None,
        callbacks=(callback,),
    )

    with pytest.raises(service.ConnectorSignInRequiredError) as caught:
        asyncio.run(service.ask_assistant("Question", None, CREDENTIALS))

    assert caught.value.connectors == ("Google Drive",)


def test_any_other_blocked_callback_fails_closed(fake_agent: FakeAgent) -> None:
    callback = agents.OpenCallback(
        id="callback-1",
        session_id="session-1",
        turn_id="turn-1",
        kind="approval",
        title="Send email",
    )
    fake_agent.fake_session.state = agents.Blocked(
        session_id="session-1",
        turn_id="turn-1",
        cursor="cursor-1",
        text=None,
        callbacks=(callback,),
    )

    with pytest.raises(service.ActionBlockedError):
        asyncio.run(service.ask_assistant("Envoie un e-mail", None, CREDENTIALS))


def test_an_upstream_agent_error_is_wrapped(fake_agent: FakeAgent) -> None:
    request = httpx.Request("POST", "https://gateway.test/v2/agents/sessions")
    response = httpx.Response(502, request=request)
    fake_agent.fake_session.state = agents.InternalServerError(
        "upstream failed", request=request, response=response
    )

    with pytest.raises(service.AssistantRunError):
        asyncio.run(service.ask_assistant("Question", None, CREDENTIALS))


def test_sources_are_optional() -> None:
    assert service.split_sources("Réponse sans source") == ("Réponse sans source", ())
