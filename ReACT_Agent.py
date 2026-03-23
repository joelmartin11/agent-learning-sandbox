"""-----------REASONING AND ACTING AGENT------------

                    START
                      |
                      |
            --------AGENT----------------
            | V                         |
   LOOP---> | |                         |
            V |                         END
          TOOLS

          The Agent should decide which one of the tools to choose and to know when to end the graph.
          """

from typing import Annotated, Sequence, TypedDict
from langchain_core.messages import BaseMessage    # The foundational class for all message types in LangGraph
from langchain_core.messages import ToolMessage    # Passes data back to LLM after it calls a tool such as the content and the tool_id
from langchain_core.messages import SystemMessage  # Message for providing instructions for the LLM
from langchain_core.tools import tool
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from dotenv import load_dotenv
from langchain_groq import ChatGroq        # This is the advanced library from langchain itself as Groq's own one is basic and doesnt have bind_tools feature
import os

load_dotenv()

"""-------->Annotated - Provides additional context without affecting the variable itself
email = Annotated[str,"This has to be a valid email format"]
print(email.__metadata__) --> This will print the the text above. We have certain formats even for the same data types right. Its for that"""

"""-----------> Sequence - To automatically handle the state updates for sequences such as by adding new messages to a chat history
When we are using graphs and nodes and updating the states there is a lot of List operations done. 
To avoid any list manipulations to the graph nodes"""

"""------->add_message is a reducer function. This is a Rule that controls how updates from nodes are combined with the existing state.
Tells us how to merge new data into the current state.
Without this function, updates would have replaced the existing value entirely.

messages = ["hi"]
without reducer = messages = ["nice to meet you"]
with = messages = ["hi","nice to meet you"]"""

api_key = os.getenv("GROQ_API_KEY")
if api_key:
    print("API key: ", api_key[:8] + "************")
else:
    raise Exception("API key not found.")

#---------------------------DEFINE AGENT STATE-------------
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages] # A list of BaseMessage objects, automatically merged/updated using LangGraph's add_messages
                                                            # Sequence is any orderly item like list, tuple etc
#--------------TOOL---------------------------
@tool(description="Add two integers and return the ans") # This is a decorator which tells  python that the below is a tool and not a node
def add(a: int, b: int) -> int:
    """Add two integers and return the sum."""
    return a + b

@tool(description="Subtract two integers and return the ans")
def subtract(a: int, b: int) -> int:
    return abs(a - b)

@tool(description="Multiply two integers and return the ans")
def multiply(a: int, b: int) -> int:
    return a * b

@tool(description="Divide two integers and return the ans")
def divide(a: int, b: int) -> float:
    return a / b
tools = [add, subtract, multiply, divide]      # Just a list containing all the tools in our code

#----------------CHOOSE MODEL--------------
model = ChatGroq(
    model="llama3-70b-8192",   # or another Groq-supported model
    groq_api_key=api_key
).bind_tools(tools) # This bind tools passes the tools list to the LLM so the model can choose which function to do

#-----------------NODES AND INITIATING OUR LLM-------------
def model_call(state: AgentState) -> AgentState:
    system_prompt = SystemMessage(content="You are my AI Assistant. Please answer my query with the best of your ability")
    response = model.invoke([system_prompt] + state["messages"]) # state["messages"] has the HumanMessage() inside of it
    return{"messages": [response]}
# add_messages is a special merge function provided by LangGraph.
# Normally, when a node returns {"messages": [...]}, it would overwrite the old list.
# But with add_messages, LangGraph *merges* the new messages into the existing list.
#
# Example:
# Initial state:
#   {"messages": []}
#
# Node returns:
#   {"messages": [AIMessage(content="Hello! How can I help you today?")]}
#
# New state after add_messages merge:
#   {"messages": [
#       AIMessage(content="Hello! How can I help you today?")
#   ]}
#
# If another node later returns:
#   {"messages": [AIMessage(content="The weather is sunny today.")]}
#
# The state becomes:
#   {"messages": [
#       AIMessage(content="Hello! How can I help you today?"),
#       AIMessage(content="The weather is sunny today.")
#   ]}

#-------------------CONDITIONAL EDGE--------------
def should_continue(state: AgentState) -> str:
    """
    - If last_message.tool_calls == [] → no tool needed → return "end".
    - Else → tool requested → return "continue".
    tool_calls (AIMessage attr) = list of tool invocations:
    [
      {
        "id": "call_123",        # unique id
        "name": "add",           # tool name
        "args": {"a": 3, "b": 5} # tool arguments
      }
    ]
    Example:
    AIMessage(content="", tool_calls=[{...}])   # model wants tool
    AIMessage(content="The result is 8", tool_calls=[])  # normal reply
    """
    messages = state["messages"]
    last_message = messages[-1]
    if not last_message.tool_calls:
        return "end"
    else:
        return "continue"

#------------THE GRAPH----------
graph = StateGraph(AgentState)
graph.add_node("our_agent", model_call)

tool_node = ToolNode(tools = tools) # Pass the List containing all the tools
graph.add_node("tools", tool_node)  # THIS IS THE TOOL NODE AS IN THE DRAWING IN THE TOP SECTION OF THIS FILE

graph.set_entry_point("our_agent") # Another way to initialise the graph

graph.add_conditional_edges(
    "our_agent",
    should_continue,
    {
        "continue": "tools", # It goes to the TOOLNODE
        "end": END
    }
)

# THE CONDITIONAL EDGE JUST PROVIDES AN EDGE FROM THE AGENT TO THE TOOL_NODE. BUT WE NEED ANOTHER EDGE THAT GOES THE OTHER WAY
graph.add_edge("tools", "our_agent")

app = graph.compile()
inputs = {"messages": [("user","Add 40 and 20")]} # This is just the same code as inputs = {"messages": [HumanMessage(content="Add 40 and 20")]}

def print_stream(stream):
    """
    Helper to stream and print messages from LangGraph.

    Data structure:

    1. Tuple message (user shorthand):
       ("role", "content")
       Example: ("user", "Add 40 and 20")

    2. BaseMessage objects (AIMessage, HumanMessage, SystemMessage):
       AIMessage(
           content="The sum of 40 and 20 is 60",
           tool_calls=[{"id":"call_1", "name":"add", "args":{"a":40,"b":20}}]
       )
       - pretty_print(): method of BaseMessage that prints role + content nicely.

    Function logic:
    - Loop over stream events.
    - Get last message: s["messages"][-1].
    - If tuple → print content.
    - Else → call message.pretty_print() or print content.
    - end="", flush=True → prints live token by token.
    """

    for s in stream:
        message = s["messages"][-1]
        if isinstance(message, tuple):
            print(message[1], end="", flush=True)
        else:
            message.pretty_print()  # prints role + content nicely
    print()  # newline at the end

# Call the helper function with the stream
print_stream(app.stream(inputs, stream_mode="values"))








