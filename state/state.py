from typing import TypedDict, Optional


class AgentState(TypedDict):
    user_query: str

    research_output: Optional[str]
    code_output: Optional[str]
    test_output: Optional[str]

    review_output: Optional[str]
    final_output: Optional[str]

    error: Optional[str]


    