from typing import Dict,TypedDict
from langgraph.graph import StateGraph

# We now create an AgentState - shared data structure
class AgentState(TypedDict):
    """ Now, when you make an object ---> p: Person = {"name": "Alice", "age": 25}
            At runtime, p is just a plain old dict.
            But the class Person exists only for the type checker’s sake.
            It’s not a normal Python class you instantiate with Person().
            If you mess up, e.g.:
            p: Person = {"name": "Alice"}  # missing age
            → a type checker (or PyCharm’s linter) will complain."""

    message : str

def greeting_node(state: AgentState) -> AgentState:
    """Simple node that adds  greeting message to the state.
       This node will update the old state (for ex, Joel is the old state)  to a new one
       like (Hey Joel, how are you doing?)"""

    state["message"] = "Hey " + state["message"] + ", how are you?"
    return state

def compliment_node(state: AgentState) -> AgentState:
    state["message"] = state["message"] + " Good luck learning LangGraph."
    return state

graph = StateGraph(AgentState)
graph.add_node("Greeter", greeting_node) # Two parameters are needed. 1 Name of the Node. 2 The actual node that wil perform the function
graph.add_node("Complimenter", compliment_node)

graph.set_entry_point("Greeter")
graph.add_edge("Greeter", "Complimenter")
graph.set_finish_point("Complimenter")
app = graph.compile()

"""app.get_graph() → gets the graph structure.
.draw_mermaid_png() → converts the graph into PNG image data (bytes).
with open("graph.png", "wb") as f: → opens/creates a file named graph.png in write-binary mode.
f.write(...) → writes the PNG bytes into that file.
👉 In simple terms: this code generates a picture of your LangGraph and saves it as graph.png.
 """
# with open("graph.png", "wb") as f:
#     f.write(app.get_graph().draw_mermaid_png())

result = app.invoke({"message" : "Joel"})  # app.invoke(...) runs the compiled graph once with the given initial state
print(result["message"])  # It passes state through all nodes and returns the final updated state





