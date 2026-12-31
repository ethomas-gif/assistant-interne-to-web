import re
from dataclasses import dataclass

from mistralai import agents
from utils.mistral import CallerCredentials

AGENT_NAME = "assistant-interne-turquoise-to"
RUN_TIMEOUT_SECONDS = 120
SOURCES_HEADING = re.compile(r"\n\s*Sources\s*:[ \t]*(?:\n|$)", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class AssistantAnswer:
    answer: str
    sources: tuple[str, ...]
    session_id: str


class AssistantRunError(RuntimeError):
    pass


class AssistantBusyError(AssistantRunError):
    pass


class ActionBlockedError(AssistantRunError):
    pass


class ConnectorSignInRequiredError(AssistantRunError):
    def __init__(self, connectors: tuple[str, ...]) -> None:
        super().__init__("Connector sign-in required")
        self.connectors = connectors


def split_sources(text: str) -> tuple[str, tuple[str, ...]]:
    match = SOURCES_HEADING.search(text)
    if match is None:
        return text.strip(), ()
    answer = text[: match.start()].strip()
    source_text = text[match.end() :].strip()
    sources = tuple(
        line.strip()[2:].strip()
        for line in source_text.splitlines()
        if line.strip().startswith(("- ", "* ")) and line.strip()[2:].strip()
    )
    if not sources and source_text:
        sources = (source_text,)
    return answer, sources


async def ask_assistant(
    question: str,
    session_id: str | None,
    credentials: CallerCredentials,
) -> AssistantAnswer:
    try:
        async with agents.Client(api_key=credentials.token, server_url=credentials.server_url) as client:
            agent = agents.Agent.load_from(agent_name=AGENT_NAME, client=client)
            session = agent.session(session_id) if session_id else await agent.start_session()
            state = await session.run(question, timeout=RUN_TIMEOUT_SECONDS)
    except TimeoutError as error:
        raise AssistantRunError("The agent did not answer before the timeout") from error
    except agents.AgentsError as error:
        raise AssistantRunError("The deployed agent refused the request") from error

    if isinstance(state, agents.Busy):
        raise AssistantBusyError("A turn is already running for this session")
    if isinstance(state, agents.Blocked):
        sign_in_names = tuple(
            request.name
            for callback in state.callbacks
            if isinstance(callback, agents.OpenSignIn)
            for request in callback.requests
        )
        if sign_in_names:
            raise ConnectorSignInRequiredError(sign_in_names)
        raise ActionBlockedError("The agent stopped for an action callback")
    if not isinstance(state, agents.Completed):
        raise AssistantRunError("The agent turn did not complete")

    text = state.text or (state.output if isinstance(state.output, str) else "")
    if not text.strip():
        raise AssistantRunError("The agent returned an empty answer")
    answer, sources = split_sources(text)
    return AssistantAnswer(answer=answer, sources=sources, session_id=state.session_id)
