from state.state import AgentState
from services.llm_service import llm_service
from prompts.prompts import CODING_PROMPT


def coding_agent(state: AgentState):

    prompt = f"""
    {CODING_PROMPT}

    User Request:
    {state['user_query']}
    """

    response = llm_service.invoke(prompt)

    return {
        "code_output": response
    }