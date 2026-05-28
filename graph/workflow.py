from langgraph.graph import StateGraph, START, END

from state.state import AgentState

from agents.research import research_agent
from agents.coding import coding_agent
from agents.testing import testing_agent
from agents.reviewer import reviewer_agent


builder = StateGraph(AgentState)


builder.add_node("research", research_agent)
builder.add_node("coding", coding_agent)
builder.add_node("testing", testing_agent)
builder.add_node("reviewer", reviewer_agent)
builder.add_edge(START, "research")
builder.add_edge(START, "coding")

builder.add_edge("coding", "testing")

builder.add_edge("research", "reviewer")
builder.add_edge("testing", "reviewer")

builder.add_edge("reviewer", END)

graph = builder.compile()