from typing import TypedDict, List
from langgraph.graph import StateGraph, END
import random

class AgentState(TypedDict):
    name: str
    number: List[int]
    counter: int

def greeting_node(state: AgentState) -> AgentState:
    state["name"] = f'Hi there, {state["name"]}'
    state["counter"] = 0                             # We do this because what is the user gives -2 as the counter number initially
    return state

def random_node(state: AgentState) -> AgentState:
    state["number"].append(random.randint(0,10))
    state["counter"] += 1
    return state

def should_continue(state: AgentState) -> str:
    if state["counter"] < 5:
        print("Entering Loop ", state["counter"])
        return "random"                                # Continue Looping
    else:
        return "end"


""" greeting -> random -> random -> random -> random -> random -> END"""

graph = StateGraph(AgentState)
graph.add_node("greeting", greeting_node)
graph.add_node("random", random_node)

graph.add_edge("greeting", "random")

graph.add_conditional_edges(
    "random",                    # Source node. In the previous one we would have used a dummy node, but here we cant as thats not the graph we want
    should_continue,             # Action or the condition
    {
        "random" : "random",
        "end" : END
    }
)

graph.set_entry_point("greeting")


app = graph.compile()

# Open the image to understand better
with open("looping_graph.png", "wb") as f:
    f.write(app.get_graph().draw_mermaid_png())

result = app.invoke({"name" : "Joel", "number" : []})
print(result)
