# Install required packages:
# pip install langchain langgraph langgraph-supervisor langchain-google-genai

from typing_extensions import TypedDict
from langchain.agents import create_agent
from langchain_core.tools import tool
from langgraph_supervisor import create_supervisor
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from IPython.display import Image, display
import os

# Set your Gemini API key
os.environ["GEMINI_API_KEY"] = "AIzaSyCsu4_wS3-0BynFmLN_9p56lUMgSeogayI"

# ============ INITIALIZAION ============
# CREATE MODEL OBJECT (not string)
model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",  # Model name
    temperature=0.7,
    api_key=os.environ["GEMINI_API_KEY"]
)

# ============ GRAPH STATE ============
class JokeState(TypedDict):
    topic: str
    joke: str
    critic_feedback: str
    improved_joke: str
    final_joke: str

# ============ TOOLS ============
@tool
def check_joke_quality(joke: str) -> dict:
    """Check if a joke has good structure (setup + punchline)"""
    has_question = "?" in joke
    has_exclamation = "!" in joke
    quality_score = sum([has_question, has_exclamation]) / 2
    return {
        "has_punchline": has_question or has_exclamation,
        "quality_score": quality_score
    }

@tool
def get_comedy_patterns(topic: str) -> str:
    """Get common comedy patterns for a specific topic"""
    patterns = {
        "cats": "laziness, hunting toys, knocking things over, cat attitude, independence",
        "dogs": "loyalty exaggeration, food motivation, walking antics, staring at owner",
        "technology": "bugs, updates, password problems, AI taking over, slow loading"
    }
    return patterns.get(topic, f"Common patterns for {topic}: wordplay, exaggeration, surprise ending, misdirection")

# ============ SPECIALIZED AGENTS ============

# Agent 1: Joke Writer Agent
joke_writer = create_agent(
    model=model,  # Pass model OBJECT, not string
    tools=[get_comedy_patterns],
    system_prompt=(
        "You are a professional comedy writer agent.\n"
        "Your task: Write a funny joke about the given topic.\n"
        "Tools available: get_comedy_patterns\n"
        "\n"
        "Instructions:\n"
        "1. Use get_comedy_patterns to understand comedy patterns\n"
        "2. Write a short joke with clear setup and punchline\n"
        "3. Make sure the joke has '?' or '!' for the punchline\n"
        "\n"
        "Return ONLY the joke text, nothing else."
    ),
    name="joke_writer"
)

# Agent 2: Critic Agent
critic = create_agent(
    model=model,  # Pass model OBJECT
    tools=[check_joke_quality],
    system_prompt=(
        "You are a strict comedy critic agent.\n"
        "Your task: Evaluate the joke and decide if it needs improvement.\n"
        "Tools available: check_joke_quality\n"
        "\n"
        "Instructions:\n"
        "1. Use check_joke_quality tool to analyze the joke\n"
        "2. Provide specific feedback on weaknesses\n"
        "3. Decide: APPROVED or NEEDS_IMPROVEMENT\n"
        "\n"
        "Return format:\n"
        "FEEDBACK: [your detailed feedback]\n"
        "DECISION: [APPROVED/NEEDS_IMPROVEMENT]"
    ),
    name="critic"
)

# Agent 3: Improver Agent
improver = create_agent(
    model=model,  # Pass model OBJECT
    tools=[get_comedy_patterns],
    system_prompt=(
        "You are a comedy editor agent.\n"
        "Your task: Improve the joke based on critic feedback.\n"
        "Tools available: get_comedy_patterns\n"
        "\n"
        "Instructions:\n"
        "1. Analyze the critic's feedback\n"
        "2. Use tools to find better comedy patterns\n"
        "3. Rewrite the joke with better wordplay, timing, or setup\n"
        "4. Ensure it has a clear punchline with '?' or '!'\n"
        "\n"
        "Return ONLY the improved joke text, nothing else."
    ),
    name="improver"
)

# Agent 4: Polisher Agent
polisher = create_agent(
    model=model,  # Pass model OBJECT
    tools=[],
    system_prompt=(
        "You are a stand-up comedian agent doing final rehearsal.\n"
        "Your task: Add a surprising twist to make the joke memorable.\n"
        "\n"
        "Instructions:\n"
        "1. Add an unexpected twist or surprise ending\n"
        "2. Make it punchy and memorable\n"
        "\n"
        "Return ONLY the final polished joke, nothing else."
    ),
    name="polisher"
)

# ============ SUPERVISOR (Orchestration Layer) ============
supervisor = create_supervisor(
    agents=[joke_writer, critic, improver, polisher],
    model=model,  # Pass model OBJECT (this was the error - was string before)
    prompt=(
        "You are a supervisor managing a comedy team: joke_writer, critic, improver, and polisher.\n"
        "\n"
        "Workflow:\n"
        "1. Start with joke_writer to create initial joke about the topic\n"
        "2. Send to critic for evaluation\n"
        "3. If critic says NEEDS_IMPROVEMENT → send to improver, then back to critic\n"
        "4. If critic says APPROVED → send to polisher for final twist\n"
        "5. After polisher finishes → return the final_joke and end the task\n"
        "\n"
        "Track the state: joke → critic_feedback → improved_joke → final_joke\n"
    )
)

# ============ COMPILE ============
multi_agent_system = supervisor.compile()

# ============ VISUALIZE ============
try:
    display(Image(multi_agent_system.get_graph().draw_mermaid_png()))
except Exception as e:
    print(f"Visualization may not work in all environments: {e}")

# ============ EXECUTE ============
config = {"configurable": {"thread_id": "joke-generator-cats-001"}}

result = multi_agent_system.invoke(
    {
        "messages": [
            HumanMessage(content="Write a funny joke about cats")
        ]
    },
    config=config
)

# ============ DISPLAY RESULTS ============
print("=== MULTI-AGENT JOKE GENERATOR (Gemini 2.5 Flash) ===\n")
print("Topic: cats\n")
print("=== CONVERSATION HISTORY ===\n")

for i, msg in enumerate(result["messages"]):
    if hasattr(msg, 'content') and msg.content:
        print(f"--- Step {i+1} ({msg.type}) ---")
        print(msg.content[:300] + "..." if len(msg.content) > 300 else msg.content)
        print()

print("=== FINAL JOKE ===")
final_message = result["messages"][-1]
print(final_message.content)