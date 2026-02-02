from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import os
import time
import json
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())

# LangGraph + LangChain
from langgraph.graph import StateGraph, END, START
from langgraph.prebuilt import ToolNode
from typing_extensions import TypedDict, Annotated
import operator
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
import httpx


class ResearchRequest(BaseModel):
    topic: str
    focus_area: Optional[str] = "all"
    time_range: Optional[str] = "month"


class ResearchResponse(BaseModel):
    result: str
    tool_calls: List[Dict[str, Any]] = []


def _init_llm():
    """Initialize the LLM based on available API keys."""
    if os.getenv("TEST_MODE"):
        class _Fake:
            def bind_tools(self, tools):
                return self
            def invoke(self, messages):
                class _Msg:
                    content = "Test research digest"
                    tool_calls: List[Dict[str, Any]] = []
                return _Msg()
        return _Fake()
    
    if os.getenv("OPENAI_API_KEY"):
        return ChatOpenAI(model="gpt-4o-mini", temperature=0.7, max_tokens=2000)
    elif os.getenv("OPENROUTER_API_KEY"):
        return ChatOpenAI(
            api_key=os.getenv("OPENROUTER_API_KEY"),
            base_url="https://openrouter.ai/api/v1",
            model=os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini"),
            temperature=0.7,
        )
    else:
        raise ValueError("Please set OPENAI_API_KEY or OPENROUTER_API_KEY in your .env")


llm = _init_llm()

# Search timeout
SEARCH_TIMEOUT = 15.0


def _compact(text: str, limit: int = 500) -> str:
    """Compact text to a maximum length."""
    if not text:
        return ""
    cleaned = " ".join(text.split())
    if len(cleaned) <= limit:
        return cleaned
    truncated = cleaned[:limit]
    last_space = truncated.rfind(" ")
    if last_space > 0:
        truncated = truncated[:last_space]
    return truncated.rstrip(",.;- ")


def _search_web(query: str) -> Optional[str]:
    """Search the web using Tavily if configured."""
    tavily_key = os.getenv("TAVILY_API_KEY")
    if not tavily_key:
        return None
    
    try:
        with httpx.Client(timeout=SEARCH_TIMEOUT) as client:
            resp = client.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": tavily_key,
                    "query": query,
                    "max_results": 5,
                    "search_depth": "advanced",
                    "include_answer": True,
                },
            )
            resp.raise_for_status()
            data = resp.json()
            answer = data.get("answer") or ""
            results = data.get("results", [])
            snippets = [f"- {item.get('title', '')}: {item.get('content', '')}" for item in results[:5]]
            combined = answer + "\n\nSources:\n" + "\n".join(snippets)
            return combined.strip()
    except Exception:
        return None


def _llm_fallback(instruction: str) -> str:
    """Use LLM when search APIs aren't available."""
    response = llm.invoke([
        SystemMessage(content="You are an AI research analyst specializing in PropTech and real estate technology. Provide concise, actionable insights."),
        HumanMessage(content=instruction),
    ])
    return response.content


# Research Digest Tools
@tool
def search_arxiv_papers(topic: str, time_range: str = "month") -> str:
    """Search for recent AI research papers on ArXiv related to the topic."""
    query = f"AI research papers {topic} arxiv recent {time_range}"
    result = _search_web(query)
    if result:
        return f"ArXiv Papers on {topic}:\n{result}"
    
    instruction = f"List 3-5 recent important AI research papers about {topic}. Include paper titles, key findings, and why they matter."
    return _llm_fallback(instruction)


@tool
def search_patents(topic: str) -> str:
    """Search for recent AI patents related to the topic."""
    query = f"AI patents {topic} Google Patents USPTO recent filings"
    result = _search_web(query)
    if result:
        return f"Patents on {topic}:\n{result}"
    
    instruction = f"Describe recent patent activity and trends in AI related to {topic}. What are major companies patenting?"
    return _llm_fallback(instruction)


@tool
def search_industry_news(topic: str) -> str:
    """Search for recent industry news and analysis about AI developments."""
    query = f"AI {topic} industry news analysis trends 2024 2025"
    result = _search_web(query)
    if result:
        return f"Industry News on {topic}:\n{result}"
    
    instruction = f"Summarize recent industry news and trends about AI {topic}. What are the key developments?"
    return _llm_fallback(instruction)


@tool
def analyze_proptech_implications(topic: str, research_summary: str) -> str:
    """Analyze what AI research means for property portals like REA Group."""
    instruction = f"""Based on AI research about "{topic}", analyze the implications for property portals like REA Group.

Research context: {research_summary[:1000]}

Provide specific analysis on:
1. Search & Discovery: How could this improve property search?
2. Buyer/Seller Experience: What features could this enable?
3. Agent Tools: How could this help real estate agents?
4. Listing Quality: Could this improve property listings?
5. Commercial Opportunity: What's the business case?
6. Strategic Recommendation: Build, Buy, Partner, or Watch?

Be specific and actionable."""
    return _llm_fallback(instruction)


@tool
def extract_ux_considerations(topic: str) -> str:
    """Extract UI/UX considerations when designing AI features."""
    instruction = f"""For AI features related to "{topic}", outline key UI/UX considerations:

1. User Trust: How to build confidence in AI recommendations?
2. Transparency: How to explain AI decisions to users?
3. Control: What controls should users have?
4. Error Handling: How to handle AI mistakes gracefully?
5. Progressive Disclosure: How to introduce AI features gradually?
6. Accessibility: Special considerations for AI interfaces?

Provide practical design guidance."""
    return _llm_fallback(instruction)


# Agent State
class ResearchState(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add]
    request: Dict[str, Any]
    papers: Optional[str]
    patents: Optional[str]
    news: Optional[str]
    proptech_analysis: Optional[str]
    ux_considerations: Optional[str]
    final_digest: Optional[str]
    tool_calls: Annotated[List[Dict[str, Any]], operator.add]


# Agents
def paper_finder_agent(state: ResearchState) -> ResearchState:
    """Find relevant papers and patents."""
    req = state["request"]
    topic = req["topic"]
    time_range = req.get("time_range", "month")
    
    prompt = f"""You are a research assistant finding AI papers and patents.
Topic: {topic}
Time range: {time_range}

Use the tools to search for:
1. ArXiv papers on this topic
2. Recent patents related to this topic
3. Industry news and analysis

Gather comprehensive research."""
    
    messages = [SystemMessage(content=prompt)]
    tools = [search_arxiv_papers, search_patents, search_industry_news]
    agent = llm.bind_tools(tools)
    
    calls: List[Dict[str, Any]] = []
    res = agent.invoke(messages)
    
    papers = ""
    patents = ""
    news = ""
    
    if getattr(res, "tool_calls", None):
        for c in res.tool_calls:
            calls.append({"agent": "paper_finder", "tool": c["name"], "args": c.get("args", {})})
        
        tool_node = ToolNode(tools)
        tr = tool_node.invoke({"messages": [res]})
        
        for msg in tr["messages"]:
            content = msg.content if hasattr(msg, 'content') else str(msg)
            if "ArXiv" in content:
                papers = content
            elif "Patents" in content:
                patents = content
            elif "News" in content or "Industry" in content:
                news = content
    
    # Fallback if no tool calls
    if not papers:
        papers = search_arxiv_papers.invoke({"topic": topic, "time_range": time_range})
    if not patents:
        patents = search_patents.invoke({"topic": topic})
    if not news:
        news = search_industry_news.invoke({"topic": topic})
    
    return {
        "messages": [SystemMessage(content="Research gathered")],
        "papers": papers,
        "patents": patents,
        "news": news,
        "tool_calls": calls
    }


def summary_agent(state: ResearchState) -> ResearchState:
    """Summarize research in plain English."""
    req = state["request"]
    topic = req["topic"]
    papers = state.get("papers", "")
    patents = state.get("patents", "")
    news = state.get("news", "")
    
    prompt = f"""Summarize the following AI research about "{topic}" in plain English.
Make it accessible for executives who aren't technical experts.

PAPERS:
{papers[:2000]}

PATENTS:
{patents[:1000]}

NEWS:
{news[:1000]}

Create a clear summary with:
1. Key Findings (3-5 bullet points)
2. Why It Matters (business impact)
3. Technology Maturity (early/emerging/mature)
4. Timeline (when could this be productionized)"""
    
    res = llm.invoke([SystemMessage(content=prompt)])
    
    return {
        "messages": [SystemMessage(content=res.content)],
        "tool_calls": []
    }


def proptech_agent(state: ResearchState) -> ResearchState:
    """Analyze PropTech implications."""
    req = state["request"]
    topic = req["topic"]
    papers = state.get("papers", "")
    
    # Get PropTech analysis
    analysis = analyze_proptech_implications.invoke({
        "topic": topic,
        "research_summary": papers[:1500]
    })
    
    # Get UX considerations
    ux = extract_ux_considerations.invoke({"topic": topic})
    
    return {
        "messages": [SystemMessage(content="PropTech analysis complete")],
        "proptech_analysis": analysis,
        "ux_considerations": ux,
        "tool_calls": [
            {"agent": "proptech", "tool": "analyze_proptech_implications", "args": {"topic": topic}},
            {"agent": "proptech", "tool": "extract_ux_considerations", "args": {"topic": topic}}
        ]
    }


def executive_brief_agent(state: ResearchState) -> ResearchState:
    """Create the final executive brief."""
    req = state["request"]
    topic = req["topic"]
    focus_area = req.get("focus_area", "all")
    
    papers = state.get("papers", "No papers found")
    patents = state.get("patents", "No patents found")
    news = state.get("news", "No news found")
    proptech = state.get("proptech_analysis", "")
    ux = state.get("ux_considerations", "")
    
    prompt = f"""Create an executive research digest for REA Group leadership about "{topic}".

RESEARCH FINDINGS:
{papers[:1500]}

PATENT LANDSCAPE:
{patents[:800]}

INDUSTRY NEWS:
{news[:800]}

PROPTECH ANALYSIS:
{proptech}

UX CONSIDERATIONS:
{ux}

Format the digest as follows:

# AI Research Digest: {topic}

## Executive Summary
(2-3 sentences on why this matters NOW)

## Key Research Findings
(Bullet points of most important findings)

## Patent & Competitive Landscape
(Who's building what)

## PropTech Implications for REA Group

### Search & Discovery Opportunities
(Specific opportunities)

### Buyer/Seller Experience
(How this could improve customer experience)

### Agent Tools
(Opportunities for agent-facing products)

### Commercial Impact
(Revenue/efficiency opportunities)

## UI/UX Considerations
(Key design considerations when implementing)

## Strategic Recommendation
(Clear recommendation: Build / Buy / Partner / Watch)

## Next Steps
(Concrete actions for product teams)

---
*Generated for REA Group Leadership | {datetime.now().strftime('%B %Y')}*
"""
    
    res = llm.invoke([SystemMessage(content=prompt)])
    
    return {
        "messages": [SystemMessage(content=res.content)],
        "final_digest": res.content,
        "tool_calls": []
    }


def build_graph():
    """Build the LangGraph workflow."""
    g = StateGraph(ResearchState)
    
    g.add_node("paper_finder", paper_finder_agent)
    g.add_node("summary", summary_agent)
    g.add_node("proptech", proptech_agent)
    g.add_node("executive_brief", executive_brief_agent)
    
    # Paper finder runs first
    g.add_edge(START, "paper_finder")
    
    # Then summary and proptech analysis in parallel
    g.add_edge("paper_finder", "summary")
    g.add_edge("paper_finder", "proptech")
    
    # Executive brief synthesizes everything
    g.add_edge("summary", "executive_brief")
    g.add_edge("proptech", "executive_brief")
    
    g.add_edge("executive_brief", END)
    
    return g.compile()


# FastAPI App
app = FastAPI(title="AI Research Digest for PropTech")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def serve_frontend():
    """Serve the frontend UI."""
    here = os.path.dirname(__file__)
    path = os.path.join(here, "..", "frontend", "index.html")
    if os.path.exists(path):
        return FileResponse(path)
    return {"message": "frontend/index.html not found"}


@app.get("/health")
def health():
    """Health check endpoint."""
    return {"status": "healthy", "service": "ai-research-digest"}


@app.post("/research-digest", response_model=ResearchResponse)
def generate_digest(req: ResearchRequest):
    """Generate a research digest for the given topic."""
    graph = build_graph()
    
    state = {
        "messages": [],
        "request": req.model_dump(),
        "tool_calls": [],
    }
    
    out = graph.invoke(state)
    
    return ResearchResponse(
        result=out.get("final_digest", "Unable to generate digest"),
        tool_calls=out.get("tool_calls", [])
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
