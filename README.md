# 🧠 AI Agent Learning Sandbox

This repository is a hands-on learning space for building and experimenting with different types of AI agents using Python.

The focus is on understanding how various agent architectures work in practice rather than building a production-ready system.

---

## 🚀 What’s Covered

This repo explores multiple agent patterns:

* **ReAct Agents** (Reasoning + Acting loop)
* **RAG (Retrieval-Augmented Generation)**
* **Memory-based Agents**
* **Graph-based Workflows**
* **Sequential and Conditional Execution**

Each file represents a small experiment or concept implementation.

---

## 📁 Project Structure

### 🔹 Agent Implementations

* `Simple_Bot_AI_AGENT.py` – Basic agent setup
* `ReACT_Agent.py` – ReAct-style reasoning agent
* `RAG_Agent.py` – Retrieval-Augmented Generation agent
* `Memory_Agent.py` – Agent with memory handling
* `DRAFTER_AGENT.py` – Drafting/response agent

---

### 🔹 Graph-Based Workflows

* `Hello_World_Graph.py` – Basic graph execution
* `Sequential_Graph.py` – Step-by-step execution flow
* `Conditional_Graph.py` – Conditional branching logic
* `Looping_Graph.py` – Loop-based execution
* `Multiple_inputs_Graph.py` – Handling multiple inputs

---

### 🔹 Assets / Outputs

* `graph.png`
* `looping_graph.png`
* `Conditional_Graph.png`

These images are **not part of the core logic**.
They are **output visualizations** of the graph workflows generated during execution.

---

### 🔹 Other Files

* `rizz_conversation.txt` – Sample interaction/log file
* `.env.example` – Example environment variables (no real secrets)
* `.gitignore` – Prevents sensitive/local files from being tracked

---

## 🔐 Environment Setup

Create a `.env` file in the root directory:

```env
GROQ_API_KEY=your_api_key_here
```

> ⚠️ Never commit your real API key. This repo uses `.env.example` as a safe reference.

---

## ▶️ How to Run

Make sure you have Python installed, then:

```bash
python Simple_Bot_AI_AGENT.py
```

You can run any file individually depending on what you want to test.

---

## 🎯 Purpose

This is a **learning-focused repository** intended to:

* Understand how AI agents are structured
* Experiment with different architectures
* Build intuition around workflows and decision logic

---

## ⚠️ Note

This is **not a production-ready project**.
Code is written for learning, experimentation, and exploration.

---

## 📌 Future Improvements

* Better folder structure (agents / graphs / utils)
* More advanced agent orchestration
* Integration with real-world datasets
* Improved documentation

---

## 👨‍💻 Author

Joel Martin
