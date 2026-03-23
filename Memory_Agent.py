from typing import TypedDict, List, Union
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
from groq import Groq
import os

#--------------LOAD APPI KEY--------------------
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
if api_key:
    print("API key: ", api_key[:8] + "************")
else:
    raise Exception("API key not found.")

#---------------------------DEFINE AGENT STATE-------------
class AgentState(TypedDict):
    """Human Message and Ai Message are actually datatypes in langgraph. So when we write
    Union[HUmanMessage, AIMessage] it allows us to have either one them in the attribute"""
    messages: List[Union[HumanMessage]]
    # messages_ai = List[AIMessage]-------------This is one way to integrate AI message in the agent, but this is a bit longer-----The other way is using UNION

#------------INITIALISE THE LLM-----------
client = Groq(api_key = api_key)

#--------NODES--------------------
def convert_to_openai(messages):
    """Convert LangChain messages into Groq/OpenAI-style dicts."""
    groq_messages = []
    for m in messages:
        if isinstance(m, HumanMessage):
            groq_messages.append({"role": "user", "content": m.content})
        elif isinstance(m, AIMessage):
            groq_messages.append({"role": "assistant", "content": m.content})
        else:
            raise ValueError(f"Unsupported message type: {type(m)}")
    return groq_messages

def process(state: AgentState) -> AgentState:
    """------AFTER ONE QN AND RESPONSE THIS IS HOW THE LIST LOOKS LIKE------
        [HumanMessage(content="Hello, how are you?", additional_kwargs={}, example=False),
        AIMessage(content="I'm doing well! How can I help you today?", additional_kwargs={}, example=False)            ]
        """

#-----------------EXPLANATION--------------------------
    """
    --------------------------------------------------------------------------------
    1. What state["messages"] actually is
    --------------------------------------------------------------------------------
    After a few turns of conversation, your state looks like:

    state["messages"] = [
        HumanMessage(content="hello my name is joel", additional_kwargs={}, response_metadata={}),
        AIMessage(content="Hello Joel. It's nice to meet you...", additional_kwargs={}, response_metadata={}),
        HumanMessage(content="whats my name", additional_kwargs={}, response_metadata={})
    ]

    So it’s a Python list of LangChain **message objects**:
    - HumanMessage  (represents user input)
    - AIMessage     (represents assistant output)
    - SystemMessage (optional system instructions)


    --------------------------------------------------------------------------------
    2. What Groq (and OpenAI API) actually expects
    --------------------------------------------------------------------------------
    Groq’s `chat.completions.create()` expects messages in the OpenAI schema:

    [
        {"role": "user", "content": "hello my name is joel"},
        {"role": "assistant", "content": "Hello Joel. It's nice to meet you..."},
        {"role": "user", "content": "whats my name"}
    ]

    So the mapping is:

    - HumanMessage   → {"role": "user", "content": "..."}
    - AIMessage      → {"role": "assistant", "content": "..."}
    - SystemMessage  → {"role": "system", "content": "..."}


    --------------------------------------------------------------------------------
    3. Why .to_dict() is not enough
    --------------------------------------------------------------------------------
    LangChain provides `.to_dict()` on messages, but that produces an **internal format**
    that looks like this:

    msg = HumanMessage(content="hello my name is joel")
    print(msg.to_dict())

    # Output:
    {"type": "human", "data": {"content": "hello my name is joel", "additional_kwargs": {}, "example": False}}

    👆 This is LangChain’s own structure (with "type" and "data") — NOT what Groq needs.


    --------------------------------------------------------------------------------
    4. Why we need a custom converter
    --------------------------------------------------------------------------------
    Some versions of LangChain have `.to_openai()`, which gives exactly the right schema.
    But in your setup, that method isn’t available, so we write a simple manual converter:

    def convert_to_openai(messages):
        groq_messages = []
        for m in messages:
            if isinstance(m, HumanMessage):
                groq_messages.append({"role": "user", "content": m.content})
            elif isinstance(m, AIMessage):
                groq_messages.append({"role": "assistant", "content": m.content})
            elif isinstance(m, SystemMessage):
                groq_messages.append({"role": "system", "content": m.content})
            else:
                raise ValueError(f"Unsupported message type: {type(m)}")
        return groq_messages


    --------------------------------------------------------------------------------
    5. What happens after conversion
    --------------------------------------------------------------------------------
    Suppose state["messages"] looks like this:

    [
        HumanMessage(content="hello my name is joel"),
        AIMessage(content="Hello Joel. It's nice to meet you..."),
        HumanMessage(content="whats my name")
    ]

    After calling convert_to_openai(state["messages"]), you’ll get:

    [
        {"role": "user", "content": "hello my name is joel"},
        {"role": "assistant", "content": "Hello Joel. It's nice to meet you..."},
        {"role": "user", "content": "whats my name"}
    ]

    This is **exactly** what Groq’s `client.chat.completions.create()` requires.

    --------------------------------------------------------------------------------
    Summary:
    - LangChain messages ≠ Groq messages
    - We convert: HumanMessage → "user", AIMessage → "assistant", SystemMessage → "system"
    - Our helper ensures Groq always receives the correct schema.
    --------------------------------------------------------------------------------
    """

    groq_messages = convert_to_openai(state["messages"])

    stream = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=groq_messages,
        stream=True
    )
    ai_response = ""
    print("\nAI: ", end="", flush=True)

    for chunk in stream:
        choice = chunk.choices[0]

        # delta may contain 'role' or 'content' or be empty
        if hasattr(choice, "delta") and hasattr(choice.delta, "content"):  # hasattr(object,  attribute) checks if an object of a class has the specified attribute in the class
            text = choice.delta.content
            if text:
                ai_response += text
                print(text, end="", flush=True)

    state["messages"].append(AIMessage(content = ai_response))
    print("\nCURRENT STATE: ", state["messages"])
    return state

#-------------SET UP THE GRAPH--------------
graph = StateGraph(AgentState)
graph.add_node("process", process)
graph.add_edge(START, "process")
graph.add_edge("process", END)
agent = graph.compile()

conversation_history = []
user_question = input("Enter your question: ")
while user_question.lower() !='exit':
    conversation_history.append(HumanMessage(content=user_question))
    result = agent.invoke({"messages": conversation_history})
    conversation_history = result["messages"]
    user_question = input("Enter your question: ")

"""There is a problem. When we exit the program the entire history gets wiped out.
---But we can create a logging file so it doesnt.
"""
with open("logging.txt", "w") as f:
    f.write("Your Conversation History\n")

    for message in conversation_history: # This is the whole history from first qn to last
        if isinstance(message, HumanMessage):
            f.write(f"You: , {message.content}\n")
        elif isinstance(message, AIMessage):
            f.write(f"AI: , {message.content}\n\n")
    f.write("End of Conversation History\n")

print("Conversation saved to log")

"""But there is also another problem. When the amount of input messages increases(The history as we are sending the whole history
to the LLM, the cost increases.
------We can use a condition that if the amount of HumanMessage cross a limit we remove the first one."""



