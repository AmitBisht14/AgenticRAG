from typing import Literal

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from state import GraphState

load_dotenv()

INTENT_CLASSIFICATION_PROMPT = """You are an intent classifier for a multi-agent assistant.

Classify the user's message into exactly one intent:

- question: The user is asking for information, explanations, or help understanding something.
- command: The user wants a specific action performed (create, update, delete, run, send, etc.).
- greeting: The user is greeting, saying goodbye, or making small social openers/closers.
- chitchat: Casual conversation that is not a question, command, or greeting.
- other: The message does not clearly fit any category above.

Use only the message content. Return the best matching intent label."""

IntentLabel = Literal["question", "command", "greeting", "chitchat", "other"]

class IntentClassification(BaseModel):
    intent: IntentLabel = Field(description="The single best intent label for the user message.")
    reasoning: str = Field(description="One short sentence explaining why this intent was chosen.")


_structured_llm = None


def _get_structured_llm():
    global _structured_llm
    if _structured_llm is None:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        _structured_llm = llm.with_structured_output(IntentClassification)
    return _structured_llm


def classify_intent(state: GraphState) -> GraphState:
    user_input = state["user_input"].strip()

    result = _get_structured_llm().invoke(
        [
            SystemMessage(content=INTENT_CLASSIFICATION_PROMPT),
            HumanMessage(content=user_input),
        ]
    )

    return {
        "intent": result.intent,
        "output": (
            f"{state['output']}\n"
            f"Detected intent: {result.intent}\n"
            f"Reason: {result.reasoning}"
        ),
    }
