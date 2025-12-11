from typing import TypedDict, List
from langchain_core.messages import HumanMessage
import ollama
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
load_dotenv()

class AgentState(TypedDict):
    messages: List[HumanMessage]

def process(state: AgentState) -> AgentState:
    # Convert LangChain messages into Ollama format
    converted = [{"role": "user", "content": msg.content} for msg in state["messages"]]

    # Call Ollama directly
    response = ollama.chat(model="llama3", messages=converted)

    ai_msg = response["message"]["content"]
    print(f"AI: {ai_msg}")

    # Add assistant message to state for context
    state["messages"].append(HumanMessage(content=ai_msg))
    return state

# Build graph
graph = StateGraph(AgentState)
graph.add_node("process", process)
graph.add_edge(START, "process")
graph.add_edge("process", END)
agent = graph.compile()

# Chat loop
userInput = input("enter: ")
chat_state = {"messages": []}

while userInput != "exit":
    chat_state["messages"] = [HumanMessage(content=userInput)]
    agent.invoke(chat_state)
    userInput = input("enter: ")
