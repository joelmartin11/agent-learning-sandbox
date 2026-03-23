"""There are multiple ways to initialise and set the graph. In this code we can see the second way of doing that.
We have imported START and END modules from the langraph package."""

from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class AgentState(TypedDict):
    num1: int
    operation: str
    num2: int
    final: int

def adder(state: AgentState) -> AgentState:
    """This node adds two nodes"""

    state["final"] = state["num1"] + state["num2"]
    return state

def subtractor(state: AgentState) -> AgentState:
    """This node subtracts two nodes"""

    state["final"] = abs(state["num1"] - state["num2"])
    return state

def decide_next_node(state: AgentState) -> str:
    """This node will select the next phase of the graph"""

    if state["operation"] == "add":
        return "addition_operation"
    elif state["operation"] == "subtract":
        return "subtraction_operation"


graph = StateGraph(AgentState)
graph.add_node("adder", adder)
graph.add_node("subtractor", subtractor)
graph.add_node("router", lambda state: state) # This is the passthrough function because decide_next_node is a conditional edge and not a node.

graph.add_edge(START, "router") # Because we need this node to branch into two nodes add and sub
graph.add_conditional_edges(
    "router",                    # This is the source node (dummy node)
    decide_next_node,                    # This is the path or the function that performs the conditional edge thing
{
        # This is the path map or the strings that are mapped to the actual nodes----- Edge : Node--------
        "addition_operation": "adder",
        "subtraction_operation": "subtractor",
    }
)

graph.add_edge("adder", END)
graph.add_edge("subtractor", END)

app = graph.compile()

# Open the png image and have a look at it
with open("Conditional_Graph.png", "wb") as f:
    f.write(app.get_graph().draw_mermaid_png())


"""------------EXPLANATION FOR THE DECIDE_NEXT_NODE THING------------------
        This function is not a normal "node" in the graph, but rather a *router*
        that decides which path the state should take next.

        - Input:
            It receives the current state (AgentState), which contains `num1`,
            `num2`, `operation`, and possibly `final`.

        - Logic:
            It checks the value of `state["operation"]`:
                * If the operation is "add", it returns the string "addition_operation"
                * If the operation is "subtract", it returns the string "subtraction_operation"
            These returned strings correspond to keys in the `graph.add_conditional_edges`
            mapping, which tell LangGraph which node to route the flow to.

        - Why not add it as a node?
            Because this is not transforming data like the `adder` or `subtractor`
            nodes. Instead, it simply decides which *edge* to follow. That’s why
            we add a dummy "router" node (a passthrough lambda), and then attach
            this function as the condition for edges coming out of it.

        - Visual representation (graph image):
            When rendered to a PNG/Mermaid diagram, the graph looks like this:

                [START] → [router] → [adder] → [END]
                                   ↘ [subtractor] → [END]

            Here, the "router" is a branching point. Depending on the state’s
            `operation`, the graph will either flow to the "adder" node or the
            "subtractor" node, and finally converge to END.

        In short, `decide_next_node` is the "traffic controller" of this workflow,
        telling the graph engine which path to follow dynamically.
"""

result = app.invoke({"num1" : 10, "num2": 20, "operation" : "add"})
print(result)






