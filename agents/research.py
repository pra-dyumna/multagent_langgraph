from state.state import AgentState
from services.llm_service import llm_service
from prompts.prompts import RESEARCH_PROMPT


def research_agent(state:AgentState):
    prompt = f"""
    {RESEARCH_PROMPT}

    User Request:
    {state['user_query']}
    """

    response = llm_service.invoke(prompt)

    return {
        "research_output": response
    }
