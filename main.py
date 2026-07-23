from dotenv import load_dotenv

load_dotenv()

from langgraph.graph import END, START, StateGraph

from intent_classifier import classify_intent
from state import GraphState


def process_input(state: GraphState) -> GraphState:
    user_input = state["user_input"].strip()
    output = f"You said: {user_input!r}. The graph processed your message successfully."
    return {"output": output}


builder = StateGraph(GraphState)
builder.add_node("process_input", process_input)
builder.add_node("classify_intent", classify_intent)
builder.add_edge(START, "process_input")
builder.add_edge("process_input", "classify_intent")
builder.add_edge("classify_intent", END)

graph = builder.compile()

def main() -> None:
    while True:
        user_input = input("Enter a message (or 'exit' to quit): ").strip()

        if user_input.lower() == "exit":
            print("Goodbye!")
            break

        if not user_input:
            print("No input provided. Please enter some text.")
            continue

        result = graph.invoke({"user_input": user_input, "output": "", "intent": ""})
        print(result["output"])


if __name__ == "__main__":
    main()
