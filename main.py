from typing import TypedDict

from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph

load_dotenv()


class GraphState(TypedDict):
    user_input: str
    output: str


def process_input(state: GraphState) -> GraphState:
    user_input = state["user_input"].strip()
    if not user_input:
        output = "No input provided. Please enter some text."
    else:
        output = f"You said: {user_input!r}. The graph processed your message successfully."
    return {"output": output}


builder = StateGraph(GraphState)
builder.add_node("process_input", process_input)
builder.add_edge(START, "process_input")
builder.add_edge("process_input", END)

graph = builder.compile()


def main() -> None:
    user_input = input("Enter a message: ")
    result = graph.invoke({"user_input": user_input, "output": ""})
    print(result["output"])


if __name__ == "__main__":
    main()
