
from state.state import AgentState
from services.llm_service import llm_service
from prompts.prompts import REVIEW_PROMPT


def reviewer_agent(state: AgentState):

    prompt = f"""
    {REVIEW_PROMPT}

    Research:
    {state.get('research_output', '')}

    Code:
    {state.get('code_output', '')}

    Tests:
    {state.get('test_output', '')}
    """

    response = llm_service.invoke(prompt)

    return {
        "final_output": response
    }