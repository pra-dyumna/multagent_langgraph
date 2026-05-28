
from state.state import AgentState
from services.llm_service import llm_service
from prompts.prompts import TESTING_PROMPT


def testing_agent(state: AgentState):

    prompt = f"""
    {TESTING_PROMPT}

    Generated Code:
    {state.get('code_output', '')}
    """

    response = llm_service.invoke(prompt)

    return {
        "test_output": response
    }