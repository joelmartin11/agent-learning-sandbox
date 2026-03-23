"""
LLM Integration with LangGraph using Groq (STREAMING VERSION)
- Streams AI response character by character
- Explains delta, choices[0], flush, roles, etc.
"""

from typing import TypedDict, List
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
import os
from groq import Groq

# -----------------------------
# STEP 1: Create .env file automatically
# -----------------------------
api_key = os.getenv("GROQ_API_KEY")


# -----------------------------
# STEP 2: Load API key
# -----------------------------
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
if not groq_api_key:
    raise ValueError("No GROQ_API_KEY found in .env file!")
print("Loaded key:", groq_api_key[:8] + "********")

# -----------------------------
# STEP 3: Define Agent State
# -----------------------------
class AgentState(TypedDict):
    messages: List[HumanMessage]

# -----------------------------
# STEP 4: Initialize Groq client
# -----------------------------
client = Groq(api_key=groq_api_key)

# -----------------------------
# STEP 5: Process function (STREAMING)
# -----------------------------
def process(state: AgentState) -> AgentState:
    """
    Sends the latest human message to Groq and streams back the assistant response.

    Key explanations:

    1. Streaming:
       - Groq sends the model output in small chunks called "delta".
       - Each delta may contain:
         * delta.role -> the role of the speaker (assistant/user)
         * delta.content -> the incremental text
         * finish_reason -> signals the end
       - We only print delta.content, because delta may sometimes only have role or be empty.

    2. Choices:
       - Groq sends 'choices' as a list.
       - Default n=1, so we use choices[0].
       - This allows multiple completions if you request more than 1.

    3. Flush:
       - print(..., flush=True) ensures the text appears immediately
         instead of being buffered (important for streaming).

    4. Example stream (simplified):
       chunk1: { "choices": [ { "delta": { "role": "assistant" } } ] }
       chunk2: { "choices": [ { "delta": { "content": "Hel" } } ] }
       chunk3: { "choices": [ { "delta": { "content": "lo, " } } ] }
       chunk4: { "choices": [ { "delta": { "content": "world!" } } ] }
       chunk5: { "choices": [ { "delta": {}, "finish_reason": "stop" } ] }

       Result printed to console: Hello, world!
    """

    user_message = state["messages"][-1].content

    # Stream from Groq
    stream = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": user_message}],
        stream=True
    )

    print("\nAI: ", end="", flush=True)

    for chunk in stream:
        # Each chunk may contain multiple choices (default n=1)
        choice = chunk.choices[0]

        # delta may contain 'role' or 'content' or be empty
        if hasattr(choice, "delta") and hasattr(choice.delta, "content"): # hasattr(object,  attribute) checks if an object of a class has the specified attribute in the class
            text = choice.delta.content
            if text:
                # Print immediately for streaming effect
                print(text, end="", flush=True)

    print("\n")  # newline after completion
    return state

# -----------------------------
# STEP 6: Build LangGraph
# -----------------------------
graph = StateGraph(AgentState)
graph.add_node("process", process)
graph.add_edge(START, "process")
graph.add_edge("process", END)
agent = graph.compile()

# -----------------------------
# STEP 7: Run agent
# -----------------------------
user_question = input("Enter your question: ")
while user_question.lower() !='exit':
    user_question = input("Enter your question: ")
    agent.invoke({"messages": [HumanMessage(content=user_question)]})
