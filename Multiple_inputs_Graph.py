from typing import TypedDict, Dict, List
from langgraph.graph import StateGraph

class AgentState(TypedDict):
    values: List[int]
    name: str
    operation: str
    result: str

def process_values(state: AgentState) -> AgentState:
    """This function handles multiple different inputs."""

    print(f"This is the initial state -> {state}")

    """Here if we would have used state["result"] to update itself,
     then we would have run into an error as result is being initialised as None in this case."""

    state["operation"].lower()
    if state["operation"] == "add":
        state["result"] = f"Hi there {state["name"]}, answer is {sum(state["values"])}"
    elif state["operation"] == "multiply":
        prod = 1
        for value in state["values"]:
            prod *= value
        state["result"] = f"Hi there {state["name"]}, your answer is {prod}"

    print(f"This is the final state -> {state}")
    return state

graph = StateGraph(AgentState)
graph.add_node("Process", process_values)

graph.set_entry_point("Process")
graph.set_finish_point("Process")

app = graph.compile() # This is very important. Because without app wew cant invoke
                      # graph.invoke() wont work because graph hasnt compiled yet

"""We can write the png function too, but it will look the very same"""

"""Notice that we didnt pass result as an input to the inital state below!
   LangGraph initialises those un passed inputs as None by default."""
ans = app.invoke({"values": [1,2,3,4], "name": "Joel","operation": "multiply"})
print(ans) # This is the new state after the node did it job