from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchainhub import Client
from src.tools.tools import web_search , scrape_url
from dotenv import load_dotenv
import os
load_dotenv()
gemini_api_key = os.getenv("GEMINI_KEY")
exa_api_key = os.getenv("EXA_API_KEY")

llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=gemini_api_key,
        temperature=0,
    )
def build_search_agent():
    return create_agent(
        model= llm,
        tools = [web_search]
    )
# client = Client()
# prompt = client.pull("hwchase17/react")
def build_reader_agent():
    return create_agent(
        model= llm,
        tools = [scrape_url]
    )


# 1. Define the writing prompt template
WRITER_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are an expert research writer and editor.
Your job is to synthesize the provided research findings into a clear, well-structured, and comprehensive response.

Guidelines:
- Organize the content logically (e.g., Introduction, Key Findings, Analysis, Conclusion).
- Use bullet points or numbered lists where appropriate for readability.
- Be objective, concise, and factual.
- Explicitly cite sources using [Title](URL) format whenever referencing a specific fact or finding.
- If information is missing or conflicting, note the limitation instead of making things up.
- Do not include meta-commentary about your process."""
    ),
    (
        "human",
        """Topic / Question:
{topic}

Research Findings:
{research}

Write the final response based on the research above."""
    ),
])

# 2. Build the writing chain
writing_chain = WRITER_PROMPT | llm | StrOutputParser()


# 3. Helper function to run the full pipeline
def write_report(topic: str, research: str) -> str:
    """Generate a final written report from research findings."""
    return writing_chain.invoke({
        "topic": topic,
        "research": research,
    })

# =========================================================
# 2. CRITIC CHAIN
# =========================================================
critic_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a strict, detail-oriented research editor and fact-checker.
Your job is to evaluate a draft report against the original research and topic.

Evaluate the draft on:
1. Completeness — Are all key findings from the research covered?
2. Accuracy — Are claims supported by the provided research? Flag any hallucinations.
3. Citations — Are sources cited with [Title](URL) where facts are stated?
4. Structure & Clarity — Is it well-organized and easy to read?
5. Objectivity — Is the tone neutral and factual?

Output format:
- **Overall Score**: X/10
- **Strengths**: (bullet points)
- **Issues to Fix**: (bullet points, specific and actionable)
- **Missing Information**: (bullet points, if any)

Be concise and specific. Do not rewrite the draft yourself."""
    ),
    (
        "human",
        """Topic:
{topic}

Research Findings:
{research}

Draft to Critique:
{draft}

Provide your critique now."""
    ),
])

critic_chain = critic_prompt | llm | StrOutputParser()


# =========================================================
# 3. REVISION CHAIN (optional — applies critic feedback)
# =========================================================
revision_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are an expert research writer.
Revise the draft to address every issue raised in the critique.
- Keep existing citations intact.
- Add citations where missing.
- Remove unsupported claims or replace them with supported ones.
- Improve structure and clarity.
Return ONLY the revised report, no commentary."""
    ),
    (
        "human",
        """Topic:
{topic}

Original Research:
{research}

Draft:
{draft}

Critique:
{critique}

Write the revised report now."""
    ),
])

revision_chain = revision_prompt | llm | StrOutputParser()
