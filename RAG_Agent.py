from typing import Annotated, Sequence, TypedDict, List
from langchain_core.messages import BaseMessage , HumanMessage, AIMessage
from langchain_core.messages import ToolMessage
from langchain_core.messages import SystemMessage
from langchain_core.tools import tool
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from operator import add as add_messages
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loader import PyPDFLoader
from langchain_chroma import Chroma
import os

"""-----------RAG------------

                    START
                      |
                      |
            ---------LLM----------------
            | V                         |
   LOOP---> | |                         |
            V |                         END
          RETRIEVER AGENT

          
"""
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")  # fetch Groq API key from environment
if api_key:
    print("API key: ", api_key[:8] + "************")  # print first few chars for debugging
else:
    raise Exception("API key not found.")  # crash if no key found

# ----------------CHOOSE MODEL + EMBEDDING MODEL--------------
model = ChatGroq(
    model="llama3-70b-8192",  # the reasoning + tool-calling model
    groq_api_key=api_key,
    temperature = 0           # Controls randomness: lower = factual & stable, higher = creative & varied
)

"""
Embedding Model Explanation:

An embedding model converts text (or other data) into a numeric vector representation. 
These vectors capture the semantic meaning of the text, allowing the model to perform tasks 
like similarity search, clustering, or retrieval-augmented generation (RAG).

Key Points:
- Each piece of text gets transformed into a high-dimensional vector.
- Vectors preserve semantic relationships: similar texts produce vectors that are close
  in the vector space, while dissimilar texts are far apart.
- LLMs like LLaMA 3 70B don’t require a matching-size embedding model; a smaller 
  embedding model can provide effective semantic search for RAG pipelines.

Example Data Structure for embeddings:

# Suppose we have some documents we want to embed:
documents = [
    "I love playing cricket on weekends.",
    "The universe is vast and full of mysteries.",
    "Python programming is fun and versatile."
]

# Using an embedding model, we convert each document into a vector:
embeddings = [
    [0.123, 0.532, -0.764, ...],   # vector representation for doc 1
    [-0.342, 0.987, 0.211, ...],   # vector representation for doc 2
    [0.765, -0.123, 0.456, ...]    # vector representation for doc 3
]

# These embeddings can now be stored in a vector database or used directly for similarity search.
# Example: To find the document most similar to a query, compute its embedding and 
# use cosine similarity to rank the stored embeddings.

Note: In Python, OpenAI embeddings return lists of floats for each input string.
"""
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-large"
)

pdf_path = "S_Resume.pdf"

# If path doesnt exit
if not os.path.exists(pdf_path):
    raise FileNotFoundError(f"File {pdf_path} not found.")

#------------------PDF LOADER--------------------
pdf_loader = PyPDFLoader(pdf_path) # PyPDFLoader is a convenience class that wraps a PDF parsing library (e.g., pypdf)
                                   # and provides a .load() method to extract text.
try:
    """Does the actual text extraction. 
    Typical result: a list of Document objects (one per page or per chunk depending on loader defaults). Each Document usually has:
    page.page_content — the extracted text (a str).
    page.metadata — a dict with keys like 'source' (the file path) and 'page' (page number/index).
    """
    pages = pdf_loader.load()
    print(f"PDF  has been loaded and has {len(pages)} pages.")
except Exception as e:
    print(f"Error loading PDF: {e}")
    raise # Without any args re_raises the original Exception, useful for tracebacks

#-----------------CHUNKING PROCESS--------------------------
"""This is a class from LangChain (or similar libraries) used to split long text into smaller, manageable pieces.

 - “Recursive” here means it tries to split intelligently:
 - First, it tries to split at paragraph breaks.
 - If a chunk is still too large, it splits at sentences.
 - If still too big, it splits at words.
 - And finally, at characters.
 - This ensures you don’t cut sentences or words unnaturally unless necessary.
 """
# This is useful because LLM's usually have token limits so that limits us to feed a whole document to it at once
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200 # Why overlap? Because when you feed these chunks into embeddings or LLMs, sometimes important context is at the edge of a chunk.
                      # Overlap ensures the context isn’t lost.
)

pages_split = text_splitter.split_documents(pages) # Now we apply the splitter on the document objects created.
