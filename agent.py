"""
Agentic SQL Query Generator
============================
Uses LangGraph's ReAct pattern with Gemma (via Ollama) as the reasoning LLM.

Architecture:
  User question
      ↓
  [LangGraph StateGraph]
      ↓
  reason_node  ← Gemma decides what tool to call
      ↓
  tool_node    ← executes get_schema / run_query / validate_sql
      ↓
  (loop back to reason_node until Gemma gives a final answer)
      ↓
  Final text answer
"""

from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

from tools import get_schema, run_query, validate_sql
from state import AgentState

# ─────────────────────────────────────────────
# 1. MODEL SETUP
# ─────────────────────────────────────────────
# ChatOllama talks to your local Ollama server (localhost:11434).
# gemma3:4b supports tool/function calling natively.
# temperature=0 makes SQL generation deterministic and consistent.
llm = ChatOllama(
    model="gemma4:e2b",   # swap to "gemma3:12b" for harder queries
    temperature=0,
)

# Bind the tools to the LLM — this sends their JSON schemas with every call
# so Gemma knows it can call them and with what arguments.
tools = [get_schema, run_query, validate_sql]
llm_with_tools = llm.bind_tools(tools)

SYSTEM_PROMPT = """You are an expert SQL assistant with access to a SQLite database.

You have three tools:
- get_schema: ALWAYS call this first. Pass a table name to inspect it, or no args to list all tables.
- validate_sql: optionally check SQL syntax before running it.
- run_query: execute a SELECT statement and get back rows.

Your workflow for every question:
1. Call get_schema() with no arguments to see all tables.
2. Call get_schema(table_name=...) for each relevant table to see columns.
3. Write the SQL query.
4. Optionally call validate_sql to check it.
5. Call run_query to execute it.
6. If run_query returns an error, analyse it carefully and retry with corrected SQL.
7. Summarise the results in plain English.

Rules:
- Only generate SELECT statements. Never use DROP, DELETE, UPDATE, INSERT.
- Always cite the SQL you ran in your final answer.
- If the question is unanswerable from the data, say so clearly.
"""


# ─────────────────────────────────────────────
# 2. GRAPH NODES
# ─────────────────────────────────────────────

def reason_node(state: AgentState) -> AgentState:
    """
    The REASON step of ReAct.
    
    Calls Gemma with the full message history. Gemma either:
      (a) returns tool_calls  → we go to tool_node next
      (b) returns plain text  → we're done, route to END
    """
    messages = state["messages"]
    
    # Inject system prompt on the very first call only
    if not any(isinstance(m, SystemMessage) for m in messages):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages
    
    response = llm_with_tools.invoke(messages)
    
    # Append the model's response to history — this is critical.
    # The entire message history IS the agent's memory.
    return {"messages": state["messages"] + [response]}


def should_continue(state: AgentState) -> str:
    """
    Router function — LangGraph calls this after reason_node to decide
    which node to go to next.
    
    Returns:
      "tools"  → model wants to call a tool (has tool_calls)
      END      → model gave a final text answer
    """
    last_message = state["messages"][-1]
    
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"   # → go to ToolNode
    
    return END           # → done, return answer to user


# ─────────────────────────────────────────────
# 3. BUILD THE GRAPH
# ─────────────────────────────────────────────
#
# Graph structure:
#
#   START → reason_node → [should_continue] → tools → reason_node → ...
#                                           ↘ END
#
# The ToolNode is a LangGraph built-in that:
#   - reads tool_calls from the last message
#   - dispatches to the right tool function
#   - appends ToolMessage(s) with results to state

tool_node = ToolNode(tools)

graph_builder = StateGraph(AgentState)

graph_builder.add_node("reason", reason_node)
graph_builder.add_node("tools", tool_node)

graph_builder.set_entry_point("reason")

# Conditional edge: after reasoning, go to tools OR end
graph_builder.add_conditional_edges(
    "reason",
    should_continue,
    {"tools": "tools", END: END}
)

# After tools execute, always go back to reason (the ReAct loop)
graph_builder.add_edge("tools", "reason")

# Compile the graph into a runnable
agent = graph_builder.compile()


# ─────────────────────────────────────────────
# 4. PUBLIC INTERFACE
# ─────────────────────────────────────────────

def run_agent(question: str, verbose: bool = True) -> str:
    """
    Run the SQL agent on a natural language question.
    
    Args:
        question: Natural language question about the database
        verbose:  Print each step as it happens
    
    Returns:
        Final answer string from the model
    """
    print(f"\n{'='*60}")
    print(f"Question: {question}")
    print('='*60)
    
    initial_state = {"messages": [HumanMessage(content=question)]}
    
    # stream_mode="values" gives us the full state after each node
    for step, state in enumerate(agent.stream(initial_state, stream_mode="values")):
        if not verbose:
            continue
        
        last_msg = state["messages"][-1]
        msg_type = type(last_msg).__name__
        
        if msg_type == "AIMessage":
            if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
                for tc in last_msg.tool_calls:
                    print(f"\n[Step {step}] Gemma → tool call: {tc['name']}({tc['args']})")
            else:
                print(f"\n[Step {step}] Gemma → final answer")
        elif msg_type == "ToolMessage":
            content_preview = str(last_msg.content)[:120]
            print(f"[Step {step}] Tool result: {content_preview}{'...' if len(str(last_msg.content)) > 120 else ''}")
    
    # The final message in state is the model's answer
    final_state = state
    return final_state["messages"][-1].content


if __name__ == "__main__":
    # Quick smoke test
    answer = run_agent("What tables are in the database?")
    print(f"\nAnswer:\n{answer}")
