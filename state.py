"""
State definition for the SQL agent graph.

LangGraph requires you to define the "shape" of your agent's state.
Every node receives the current state and returns a partial update.

The `messages` key uses add_messages as its reducer — this means
when a node returns {"messages": [new_msg]}, LangGraph APPENDS
new_msg to the existing list rather than replacing it.

This append-only behaviour is what gives the agent its memory:
the full conversation history (including tool calls and results)
accumulates in state["messages"] across the entire run.
"""

from typing import Annotated
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """
    The only state our agent needs: a list of messages.
    
    - HumanMessage:  the user's question
    - SystemMessage: the agent's persona/instructions (injected once)
    - AIMessage:     Gemma's responses (may contain tool_calls)
    - ToolMessage:   results returned by tool execution
    
    add_messages is the reducer — it appends rather than replaces,
    giving the agent a growing conversation history as its memory.
    """
    messages: Annotated[list[BaseMessage], add_messages]
