from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import os
import time
import json
import sqlite3
import hashlib
from datetime import datetime, timedelta
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())

# Arize AX tracing (optional: only when ARIZE_SPACE_ID and ARIZE_API_KEY are set)
if os.getenv("ARIZE_SPACE_ID") and os.getenv("ARIZE_API_KEY"):
    from arize.otel import register, Transport
    from openinference.instrumentation.langchain import LangChainInstrumentor
    from openinference.instrumentation.openai import OpenAIInstrumentor
    _project = os.getenv("ARIZE_PROJECT_NAME", "ai-research-digest")
    _tracer_provider = register(
        space_id=os.getenv("ARIZE_SPACE_ID"),
        api_key=os.getenv("ARIZE_API_KEY"),
        project_name=_project,
        endpoint="https://otlp.arize.com/v1/traces",
        transport=Transport.HTTP,
        log_to_console=True,  # print spans in terminal to verify tracing works
    )
    LangChainInstrumentor().instrument(tracer_provider=_tracer_provider)
    OpenAIInstrumentor().instrument(tracer_provider=_tracer_provider)
    print(f"[Arize] Tracing enabled for project: {_project}")

# LangGraph + LangChain
from langgraph.graph import StateGraph, END, START
from langgraph.prebuilt import ToolNode
from typing_extensions import TypedDict, Annotated
import operator
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
import httpx
import xml.etree.ElementTree as ET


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

# #region agent log
import uuid as _uuid
_DEBUG_LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".cursor", "debug.log")
def _dlog(location: str, message: str, data: dict, hypothesis_id: str):
    """Append one NDJSON debug line AND print to stdout."""
    try:
        entry = json.dumps({"id": f"log_{int(time.time()*1000)}_{_uuid.uuid4().hex[:6]}", "timestamp": int(time.time()*1000), "location": location, "message": message, "data": data, "hypothesisId": hypothesis_id})
        print(f"[DEBUG] {entry}", flush=True)
        with open(_DEBUG_LOG_PATH, "a") as f:
            f.write(entry + "\n")
    except Exception as e:
        print(f"[DEBUG-ERR] {location}: {e}", flush=True)
# #endregion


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


def _retry(fn, retries: int = 2, backoff: float = 2.0):
    """Run fn() up to `retries` times with exponential backoff. Returns None on total failure."""
    for attempt in range(retries):
        result = fn()
        if result is not None:
            return result
        if attempt < retries - 1:
            time.sleep(backoff * (attempt + 1))
    return None


def _search_web(query: str, include_domains: Optional[List[str]] = None) -> Optional[str]:
    """Search the web using Tavily if configured. Returns structured markdown with links."""
    tavily_key = os.getenv("TAVILY_API_KEY")
    # #region agent log
    _dlog("main.py:_search_web:entry", "Tavily search entry", {"has_key": bool(tavily_key), "key_prefix": (tavily_key or "")[:10], "query": query[:80], "include_domains": include_domains}, "A")
    # #endregion
    if not tavily_key:
        return None

    def _do_search() -> Optional[str]:
        try:
            payload: Dict[str, Any] = {
                "api_key": tavily_key,
                "query": query,
                "max_results": 5,
                "search_depth": "advanced",
                "include_answer": True,
            }
            if include_domains:
                payload["include_domains"] = include_domains

            with httpx.Client(timeout=SEARCH_TIMEOUT, follow_redirects=True) as client:
                resp = client.post("https://api.tavily.com/search", json=payload)
                # #region agent log
                _dlog("main.py:_search_web:response", "Tavily API response", {"status_code": resp.status_code, "body_preview": resp.text[:300]}, "A")
                # #endregion
                resp.raise_for_status()
                data = resp.json()
                answer = data.get("answer") or ""
                results = data.get("results", [])
                items = []
                for item in results[:5]:
                    title = item.get("title", "Untitled")
                    url = item.get("url", "")
                    snippet = _compact(item.get("content", ""), 200)
                    if url:
                        items.append(f"- **[{title}]({url})** — {snippet}")
                    else:
                        items.append(f"- **{title}** — {snippet}")
                combined = answer + "\n\n" + "\n".join(items) if items else answer
                # #region agent log
                _dlog("main.py:_search_web:result", "Tavily result built", {"num_results": len(results), "has_items": bool(items), "result_len": len(combined.strip()) if combined else 0}, "A")
                # #endregion
                return combined.strip() or None
        except Exception as exc:
            # #region agent log
            _dlog("main.py:_search_web:error", "Tavily search EXCEPTION", {"error_type": type(exc).__name__, "error_msg": str(exc)[:300]}, "A")
            # #endregion
            return None

    return _retry(_do_search)


def _llm_fallback(instruction: str) -> str:
    """Use LLM when search APIs aren't available. Output is clearly labeled as AI-generated."""
    response = llm.invoke([
        SystemMessage(content=(
            "You are an AI research analyst specialising in PropTech and real estate technology. "
            "Your audience is VPs of Product and Design at a property portal — smart, strategic "
            "leaders who are NOT engineers. Write in plain, jargon-free English.\n\n"
            f"{_STAKEHOLDERS}\n\n"
            "Focus on business impact, customer experience, and actionable insights. "
            "IMPORTANT: You do NOT have access to live search results. Base your response "
            "on your general training knowledge and clearly note that this is not sourced "
            "from a live search."
        )),
        HumanMessage(content=instruction),
    ])
    return "⚠️ Note: The following is based on AI general knowledge, not live search results.\n\n" + response.content


def _search_arxiv(query: str, max_results: int = 5) -> Optional[str]:
    """Search the real ArXiv API for papers. Free, no API key needed."""

    def _do_search() -> Optional[str]:
        try:
            with httpx.Client(timeout=30.0, follow_redirects=True) as client:
                resp = client.get(
                    "https://export.arxiv.org/api/query",
                    params={
                        "search_query": f"all:{query}",
                        "start": 0,
                        "max_results": max_results,
                        "sortBy": "submittedDate",
                        "sortOrder": "descending",
                    },
                )
                # #region agent log
                _dlog("main.py:_search_arxiv:response", "ArXiv API response", {"status_code": resp.status_code, "body_len": len(resp.text), "body_preview": resp.text[:300]}, "B")
                # #endregion
                resp.raise_for_status()

            # Parse Atom XML response
            ns = {"atom": "http://www.w3.org/2005/Atom"}
            root = ET.fromstring(resp.text)
            entries = root.findall("atom:entry", ns)

            # #region agent log
            _dlog("main.py:_search_arxiv:parsed", "ArXiv entries parsed", {"num_entries": len(entries), "query": query[:80]}, "B")
            # #endregion
            if not entries:
                return None

            papers: List[str] = []
            for entry in entries:
                title = (entry.findtext("atom:title", "", ns) or "").strip().replace("\n", " ")
                summary = (entry.findtext("atom:summary", "", ns) or "").strip().replace("\n", " ")
                published = (entry.findtext("atom:published", "", ns) or "")[:10]  # YYYY-MM-DD
                link = ""
                for lnk in entry.findall("atom:link", ns):
                    if lnk.get("type") == "text/html":
                        link = lnk.get("href", "")
                        break
                if not link:
                    link = (entry.findtext("atom:id", "", ns) or "")
                authors = [a.findtext("atom:name", "", ns) for a in entry.findall("atom:author", ns)]
                author_str = ", ".join(authors[:3])
                if len(authors) > 3:
                    author_str += " et al."
                compact_summary = _compact(summary, 300)

                # Use markdown link so the URL survives into the final digest
                if link:
                    papers.append(
                        f"- **[{title}]({link})**\n"
                        f"  Authors: {author_str} | Published: {published}\n"
                        f"  {compact_summary}"
                    )
                else:
                    papers.append(
                        f"- **{title}**\n"
                        f"  Authors: {author_str} | Published: {published}\n"
                        f"  {compact_summary}"
                    )

            return "\n\n".join(papers)
        except Exception as exc:
            # #region agent log
            _dlog("main.py:_search_arxiv:error", "ArXiv search EXCEPTION", {"error_type": type(exc).__name__, "error_msg": str(exc)[:300]}, "B")
            # #endregion
            return None

    return _retry(_do_search)


# Research Digest Tools
# ── Source tags ────────────────────────────────────────────────────────────────
# Every search result is prefixed with a source badge so the executive brief
# can carry provenance through to the final output.
_SRC_ARXIV = "[source: ArXiv]"
_SRC_WEB   = "[source: Web Search]"
_SRC_AI    = "[source: AI-generated]"
_SRC_GOOGLE = "[source: Google AI Blog]"
_SRC_OPENAI = "[source: OpenAI Blog]"
_SRC_ANTHROPIC = "[source: Anthropic Blog]"


@tool
def search_arxiv_papers(topic: str, time_range: str = "month") -> str:
    """Search for recent AI research papers on ArXiv related to the topic."""
    arxiv_result = _search_arxiv(topic)
    if arxiv_result:
        return f"{_SRC_ARXIV}\n\n{arxiv_result}"

    query = f"AI research papers {topic} arxiv recent {time_range}"
    web_result = _search_web(query)
    if web_result:
        return f"{_SRC_WEB}\n\n{web_result}"
    
    instruction = f"Describe the general landscape of AI research related to {topic}. What are the key themes and directions? Do NOT invent specific paper titles or authors."
    return _llm_fallback(instruction)


@tool
def search_patents(topic: str) -> str:
    """Search for recent AI patents related to the topic."""
    query = f"AI patents {topic} Google Patents USPTO recent filings"
    result = _search_web(query)
    if result:
        return f"{_SRC_WEB}\n\n{result}"
    
    instruction = f"Describe general patent trends in AI related to {topic}. What areas are major companies likely investing in? Do NOT invent specific patent numbers or titles."
    return _llm_fallback(instruction)


@tool
def search_industry_news(topic: str) -> str:
    """Search for recent industry news and analysis about AI developments."""
    query = f"AI {topic} industry news analysis trends 2025 2026"
    result = _search_web(query)
    if result:
        return f"{_SRC_WEB}\n\n{result}"
    
    instruction = f"Describe general industry trends around AI {topic}. What directions is the industry heading? Do NOT invent specific article titles, quotes, or company announcements."
    return _llm_fallback(instruction)


@tool
def search_google_ai_blog(topic: str) -> str:
    """Search Google AI / DeepMind blogs for recent posts about the topic."""
    result = _search_web(
        f"{topic} AI research announcements site:blog.google OR site:deepmind.google",
        include_domains=["blog.google", "deepmind.google", "ai.google"],
    )
    if result:
        return f"{_SRC_GOOGLE}\n\n{result}"

    result = _search_web(f"Google AI DeepMind {topic} latest announcements 2025 2026")
    if result:
        return f"{_SRC_WEB}\n\n{result}"

    instruction = f"Describe recent Google AI / DeepMind developments related to {topic}. What has Google published or announced? Do NOT invent specific blog post titles or URLs."
    return _llm_fallback(instruction)


@tool
def search_openai_blog(topic: str) -> str:
    """Search OpenAI blog and research pages for recent posts about the topic."""
    result = _search_web(
        f"{topic} OpenAI research announcements site:openai.com",
        include_domains=["openai.com"],
    )
    if result:
        return f"{_SRC_OPENAI}\n\n{result}"

    result = _search_web(f"OpenAI {topic} latest research announcements 2025 2026")
    if result:
        return f"{_SRC_WEB}\n\n{result}"

    instruction = f"Describe recent OpenAI developments related to {topic}. What has OpenAI published or announced? Do NOT invent specific blog post titles or URLs."
    return _llm_fallback(instruction)


@tool
def search_anthropic_blog(topic: str) -> str:
    """Search Anthropic blog and research pages for recent posts about the topic."""
    result = _search_web(
        f"{topic} Anthropic Claude research site:anthropic.com",
        include_domains=["anthropic.com"],
    )
    if result:
        return f"{_SRC_ANTHROPIC}\n\n{result}"

    result = _search_web(f"Anthropic Claude {topic} latest research 2025 2026")
    if result:
        return f"{_SRC_WEB}\n\n{result}"

    instruction = f"Describe recent Anthropic/Claude developments related to {topic}. What has Anthropic published or announced? Do NOT invent specific blog post titles or URLs."
    return _llm_fallback(instruction)


@tool
def analyze_proptech_implications(topic: str, research_summary: str) -> str:
    """Analyze what AI research means for property portals and PropTech."""
    instruction = f"""Based on AI research about "{topic}", analyze the implications for a property portal.

Research context: {_compact(research_summary, 1000)}

Analyse the impact on EACH stakeholder separately. Be concrete — name a specific
scenario or workflow that changes, not a vague "could improve the experience."

1. **Buyers & Renters** — How does their property search or decision-making
   change? Give a concrete example (e.g. "A renter comparing 3 apartments could
   see AI-generated neighbourhood walkability scores instead of just a map pin").

2. **Sellers & Landlords** — How does listing, pricing, or attracting leads
   change? Give a concrete example (e.g. "A landlord could auto-generate a
   compelling listing description from 5 phone photos").

3. **Real Estate Agents** — How does their daily workflow, lead gen, or client
   service change? Give a concrete example (e.g. "An agent could get a
   morning briefing of which leads are most likely to convert this week").

4. **Listing Quality** — Could this improve the quality, richness, or
   accuracy of property listings on the portal?

5. **Commercial Opportunity for the Portal** — What's the revenue,
   engagement, or competitive differentiation angle? Be specific about
   which metric moves and why.

6. **Strategic Recommendation** — Build, Buy, Partner, or Watch? Why?

Be specific and actionable. No generic statements."""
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


# Audience context shared across ALL focus areas
_AUDIENCE = (
    "The audience is VPs of Product and Design at a property portal. "
    "They are NOT engineers. Write in plain English they can understand. "
    "HOWEVER — always NAME the specific technology or technique (e.g. RAG, embeddings, "
    "fine-tuning, vector search, multi-modal models, knowledge graphs, reinforcement "
    "learning, diffusion models, etc.). Immediately after naming it, add a short "
    "plain-English explanation in parentheses or a follow-up clause. "
    "Example: 'Semantic search (using embeddings — a technique that converts text into "
    "numerical representations so the AI matches by meaning, not keywords) could let "
    "buyers describe what they want in their own words.' "
    "Focus on what things MEAN for the business, the customer experience, and the "
    "product roadmap — but always ground the insight in the named technology."
)

# Stakeholder personas — injected into prompts so the LLM always grounds its
# analysis in concrete "so what" for real people, not generic industry talk.
_STAKEHOLDERS = (
    "When analysing implications, ALWAYS consider these FOUR distinct stakeholders "
    "and be specific about WHO benefits and HOW:\n\n"
    "1. **Buyers & Renters** — consumers searching for property on the portal. "
    "What matters to them: finding the right home faster, better personalised "
    "recommendations, less noise, confidence in their decision, understanding "
    "neighbourhoods and pricing. Think concretely: 'How does a first-home buyer "
    "in Sydney benefit?' or 'How does a renter comparing apartments benefit?'\n\n"
    "2. **Sellers & Landlords** — property owners listing on the portal. "
    "What matters to them: faster time-to-sale or time-to-lease, higher quality "
    "leads, better pricing guidance, easier listing creation, more exposure for "
    "their property.\n\n"
    "3. **Real Estate Agents** — your paying B2B customers who use the portal "
    "daily. What matters to them: saving time on admin, generating more leads, "
    "managing listings efficiently, creating better property descriptions and "
    "photos, standing out from competing agents, closing deals faster.\n\n"
    "4. **The Portal itself** — your business. What matters: engagement metrics, "
    "search-to-enquiry conversion, revenue (subscriptions, ads, premium "
    "listings, developer partnerships), competitive differentiation vs. other "
    "portals like Domain or Zillow.\n\n"
    "For EACH insight, name the stakeholder and describe the SPECIFIC change in "
    "their experience. Never say 'improves the experience' — say WHO's experience, "
    "and WHAT changes for them in plain English."
)

# Focus area configuration — controls which TOPICS get more attention,
# while always keeping the tone non-technical and executive-friendly.
FOCUS_AREA_CONFIG = {
    "technology": {
        "label": "Technology & Architecture",
        "search_suffix": "technical architecture implementation methods benchmarks",
        "proptech_emphasis": f"{_AUDIENCE} Within that context, give extra attention to what's technically feasible today vs. tomorrow, how hard it would be to build or integrate, and what the engineering investment looks like — but explain all of this in business terms, not code.",
        "brief_instruction": f"{_AUDIENCE} Spend more space on technical feasibility, build-vs-buy effort, and integration considerations — but always framed as 'what does this mean for our roadmap and timelines', never as engineering specs.",
    },
    "ux": {
        "label": "UI/UX for AI",
        "search_suffix": "user experience interface design interaction patterns usability",
        "proptech_emphasis": f"{_AUDIENCE} Give extra attention to how these AI capabilities could change the user experience — new interaction patterns, trust signals, personalisation, and accessibility. Frame everything as customer impact.",
        "brief_instruction": f"{_AUDIENCE} Spend more space on UX patterns, user trust, interaction models, and design implications. Expand the UI/UX Considerations section. Frame everything through the lens of customer experience and design decisions.",
    },
    "strategy": {
        "label": "Strategic & Commercial",
        "search_suffix": "business impact market strategy competitive advantage ROI",
        "proptech_emphasis": f"{_AUDIENCE} Give extra attention to competitive positioning, revenue opportunity, market timing, and strategic recommendations (build, buy, partner, or watch). Frame everything as business decisions.",
        "brief_instruction": f"{_AUDIENCE} Spend more space on competitive landscape, commercial impact, market timing, and clear build/buy/partner recommendations. Frame everything as strategic choices for leadership.",
    },
    "all": {
        "label": "All Areas",
        "search_suffix": "",
        "proptech_emphasis": f"{_AUDIENCE} Provide a balanced analysis covering feasibility, user experience, and commercial opportunity equally.",
        "brief_instruction": f"{_AUDIENCE} Provide a balanced digest giving equal weight to technology readiness, UX implications, and strategic opportunity.",
    },
}


def _get_focus_config(focus_area: str) -> Dict[str, str]:
    """Get the configuration for a given focus area, defaulting to 'all'."""
    return FOCUS_AREA_CONFIG.get(focus_area, FOCUS_AREA_CONFIG["all"])


# Agent State
class ResearchState(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add]
    request: Dict[str, Any]
    papers: Optional[str]
    patents: Optional[str]
    news: Optional[str]
    ai_lab_updates: Optional[str]  # Google AI, OpenAI, Anthropic
    proptech_analysis: Optional[str]
    ux_considerations: Optional[str]
    final_digest: Optional[str]
    tool_calls: Annotated[List[Dict[str, Any]], operator.add]


# Agents
def paper_finder_agent(state: ResearchState) -> ResearchState:
    """Find relevant papers, patents, and AI lab updates."""
    req = state["request"]
    topic = req["topic"]
    time_range = req.get("time_range", "month")
    focus_area = req.get("focus_area", "all")
    focus_cfg = _get_focus_config(focus_area)
    
    # Enrich the search topic with focus-specific terms
    search_topic = topic
    if focus_cfg["search_suffix"]:
        search_topic = f"{topic} {focus_cfg['search_suffix']}"

    # All available research tools
    all_tools = [
        search_arxiv_papers, search_patents, search_industry_news,
        search_google_ai_blog, search_openai_blog, search_anthropic_blog,
    ]

    prompt = f"""You are a research assistant finding AI papers, patents, and
the latest updates from major AI labs.

Topic: {topic}
Focus: {focus_cfg['label']}
Time range: {time_range}

Use ALL of the following tools (call every one):
1. search_arxiv_papers — academic papers
2. search_patents — patent filings
3. search_industry_news — general industry news
4. search_google_ai_blog — Google AI / DeepMind updates
5. search_openai_blog — OpenAI updates
6. search_anthropic_blog — Anthropic / Claude updates

Call each tool once. Use the topic "{topic}" for all of them."""
    
    messages = [SystemMessage(content=prompt)]
    agent = llm.bind_tools(all_tools)
    
    calls: List[Dict[str, Any]] = []
    res = agent.invoke(messages)
    
    papers = ""
    patents = ""
    news = ""
    google_ai = ""
    openai_updates = ""
    anthropic_updates = ""
    
    if getattr(res, "tool_calls", None):
        tool_call_names = {c["id"]: c["name"] for c in res.tool_calls}
        for c in res.tool_calls:
            calls.append({"agent": "paper_finder", "tool": c["name"], "args": c.get("args", {})})
        
        tool_node = ToolNode(all_tools)
        tr = tool_node.invoke({"messages": [res]})
        
        for msg in tr["messages"]:
            content = msg.content if hasattr(msg, 'content') else str(msg)
            tool_name = tool_call_names.get(getattr(msg, 'tool_call_id', ''), '')
            if tool_name == "search_arxiv_papers":
                papers = content
            elif tool_name == "search_patents":
                patents = content
            elif tool_name == "search_industry_news":
                news = content
            elif tool_name == "search_google_ai_blog":
                google_ai = content
            elif tool_name == "search_openai_blog":
                openai_updates = content
            elif tool_name == "search_anthropic_blog":
                anthropic_updates = content
    
    # Fallback: invoke missing tools in PARALLEL instead of one-by-one
    _fallback_tasks: Dict[str, Any] = {}
    if not papers:
        _fallback_tasks["papers"] = lambda: search_arxiv_papers.invoke({"topic": search_topic, "time_range": time_range})
    if not patents:
        _fallback_tasks["patents"] = lambda: search_patents.invoke({"topic": search_topic})
    if not news:
        _fallback_tasks["news"] = lambda: search_industry_news.invoke({"topic": search_topic})
    if not google_ai:
        _fallback_tasks["google_ai"] = lambda: search_google_ai_blog.invoke({"topic": topic})
    if not openai_updates:
        _fallback_tasks["openai_updates"] = lambda: search_openai_blog.invoke({"topic": topic})
    if not anthropic_updates:
        _fallback_tasks["anthropic_updates"] = lambda: search_anthropic_blog.invoke({"topic": topic})

    if _fallback_tasks:
        with ThreadPoolExecutor(max_workers=len(_fallback_tasks)) as pool:
            futures = {pool.submit(fn): name for name, fn in _fallback_tasks.items()}
            for future in as_completed(futures):
                name = futures[future]
                try:
                    result = future.result()
                except Exception:
                    result = ""
                if name == "papers":
                    papers = result
                elif name == "patents":
                    patents = result
                elif name == "news":
                    news = result
                elif name == "google_ai":
                    google_ai = result
                elif name == "openai_updates":
                    openai_updates = result
                elif name == "anthropic_updates":
                    anthropic_updates = result

    # Combine AI lab updates into a single block
    ai_lab_updates = (
        f"### Google AI / DeepMind\n{google_ai}\n\n"
        f"### OpenAI\n{openai_updates}\n\n"
        f"### Anthropic / Claude\n{anthropic_updates}"
    )
    
    return {
        "messages": [SystemMessage(content="Research gathered")],
        "papers": papers,
        "patents": patents,
        "news": news,
        "ai_lab_updates": ai_lab_updates,
        "tool_calls": calls
    }


def summary_agent(state: ResearchState) -> ResearchState:
    """Summarize research in plain English."""
    req = state["request"]
    topic = req["topic"]
    papers = state.get("papers", "")
    patents = state.get("patents", "")
    news = state.get("news", "")
    ai_labs = state.get("ai_lab_updates", "")
    
    prompt = f"""Summarize the following AI research about "{topic}" in plain English.
Make it accessible for executives who aren't technical experts.

{_STAKEHOLDERS}

PAPERS:
{_compact(papers, 2000)}

PATENTS:
{_compact(patents, 1000)}

NEWS:
{_compact(news, 1000)}

AI LAB UPDATES:
{_compact(ai_labs, 1000)}

Create a clear summary with:
1. Key Findings (3-5 bullet points, keep any markdown links from the source)
2. So What for Buyers & Renters (1-2 concrete examples of how their property search changes)
3. So What for Sellers, Landlords & Agents (1-2 concrete examples of how their workflow or outcomes improve)
4. So What for the Portal (how this could move engagement, conversion, or revenue)
5. Technology Maturity (early/emerging/mature)
6. Timeline (when could this be productionized)"""
    
    res = llm.invoke([SystemMessage(content=prompt)])
    
    return {
        "messages": [SystemMessage(content=res.content)],
        "tool_calls": []
    }


def proptech_agent(state: ResearchState) -> ResearchState:
    """Analyze PropTech implications."""
    req = state["request"]
    topic = req["topic"]
    focus_area = req.get("focus_area", "all")
    focus_cfg = _get_focus_config(focus_area)
    papers = state.get("papers", "")
    
    # Get PropTech analysis, enriched with focus-area emphasis
    analysis = analyze_proptech_implications.invoke({
        "topic": topic,
        "research_summary": _compact(papers, 1500) + f"\n\nFOCUS EMPHASIS: {focus_cfg['proptech_emphasis']}"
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
    focus_cfg = _get_focus_config(focus_area)
    
    papers = state.get("papers", "No papers found")
    patents = state.get("patents", "No patents found")
    news = state.get("news", "No news found")
    ai_labs = state.get("ai_lab_updates", "No AI lab updates found")
    proptech = state.get("proptech_analysis", "")
    ux = state.get("ux_considerations", "")
    
    prompt = f"""Create an executive research digest about "{topic}".

AUDIENCE & FOCUS: {focus_cfg['brief_instruction']}

{_STAKEHOLDERS}

─── RAW RESEARCH (preserve all markdown links!) ───

ARXIV PAPERS:
{papers}

PATENT LANDSCAPE:
{patents}

INDUSTRY NEWS:
{news}

AI LAB UPDATES (Google, OpenAI, Anthropic):
{ai_labs}

PROPTECH ANALYSIS:
{proptech}

UX CONSIDERATIONS:
{ux}

─── FORMATTING RULES (follow strictly) ───

1. LINKS — THIS IS CRITICAL:
   - If the raw research above contains markdown links like [Title](url), you MUST
     copy them EXACTLY into your output. Do NOT strip URLs. Do NOT rewrite the link
     text without keeping the URL. Do NOT invent URLs that aren't in the raw data.
   - For AI Lab Updates (Google, OpenAI, Anthropic): the raw data often contains
     links like **[Blog Post Title](https://...)** — carry these through into the
     AI Lab Updates section of your output.
   - For web search results: they contain links like **[Article Title](https://...)**
     — keep these in the relevant section (Patents, News, etc.).
   - CORRECT: **[Gemini 2.0 Announcement](https://blog.google/...)** — explanation. *Google AI Blog*
   - WRONG: **Gemini 2.0 Announcement** — explanation. *Google AI Blog* (link stripped!)
   - If a section genuinely has NO links in the raw data, that's fine — but never
     strip links that ARE there.

2. SOURCE BADGES: Each section's raw data starts with a source tag like
   [source: ArXiv] or [source: AI-generated]. Carry these through:
   - After each bullet that comes from a specific source, append the badge in
     italics, e.g. *ArXiv* or *Google AI Blog* or *AI-generated*.
   - If a finding has no live source, mark it *AI-generated*.

3. TECHNOLOGY NAMES: Always name the specific AI technology or technique being
   discussed (e.g. RAG, embeddings, fine-tuning, transformer, diffusion model,
   knowledge graph). Follow the name with a brief plain-English explanation.
   CORRECT: "**Retrieval-Augmented Generation (RAG)** — a technique where the AI
   looks up real data before answering — could ensure property price estimates are
   based on actual sales, not guesswork."
   WRONG: "AI could ensure property price estimates are based on actual sales."

4. BREVITY: Use bullet points, not paragraphs. Max 3 bullets per sub-section.
   Each bullet: bold lead-in + 1-2 sentences max.

5. "SO WHAT" RULE: Every bullet must answer "so what does this mean for someone
   in the property market?" — never leave an insight hanging without a concrete
   stakeholder impact.

6. STRUCTURE: Use the exact markdown template below. Do not add extra sections.

─── TEMPLATE ───

# {topic}

## Executive Summary
> 2-3 sentences on why this matters NOW for a property portal. Name at least
> one specific stakeholder (buyer, renter, agent, seller) and what changes for them.

## Key Papers & Research
- **[Paper Title](url)** — One-sentence plain-English takeaway, plus one sentence on what it could mean for property search or listings. *source*
- (repeat for top 3-5 papers; include link if available)

## AI Lab Updates
### Google AI / DeepMind
- **[Finding or announcement title](url-if-available)** — Name the technology, explain simply, then what it means for property portals. *source*
### OpenAI
- **[Finding or announcement title](url-if-available)** — Name the technology, explain simply, then what it means for property portals. *source*
### Anthropic / Claude
- **[Finding or announcement title](url-if-available)** — Name the technology, explain simply, then what it means for property portals. *source*

## Patent & Competitive Landscape
- **Bold finding** — Who is doing what and why a property portal should care. *source*

## What This Means for People in Property

### For Buyers & Renters
- **Bold insight** — A specific, concrete example of how their property search or decision-making improves (e.g. "A first-home buyer could get AI-matched suburbs based on commute time + lifestyle, not just price and bedrooms"). *source*
- (1-2 more bullets)

### For Sellers & Landlords
- **Bold insight** — A specific, concrete example of how their listing, pricing, or lead quality improves (e.g. "A landlord could auto-generate a compelling listing from phone photos, cutting listing time from 2 hours to 10 minutes"). *source*
- (1-2 more bullets)

### For Real Estate Agents
- **Bold insight** — A specific, concrete example of how their workflow, lead gen, or client service improves (e.g. "Agents could get a weekly AI briefing on which seller leads are most likely to list, prioritising their outreach"). *source*
- (1-2 more bullets)

### For the Portal (Commercial Impact)
- **Bold insight** — Specific revenue, engagement, or competitive differentiation opportunity (e.g. "Could power a premium 'AI-matched leads' product for agents at $X/month"). *source*
- (1-2 more bullets)

## UX Considerations
- **Bold point** — 1-2 sentences on design implications for the portal. *source*

## Strategic Recommendation
State one of: **Build** / **Buy** / **Partner** / **Watch** — then 2-3 sentences of rationale tied to the stakeholder impacts above.

## Next Steps
1. First action (be specific — who should do what)
2. Second action
3. Third action

---
*Generated by AI Research Digest | {datetime.now().strftime('%B %Y')}*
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


# Compile graph once at module level (reused across all requests)
research_graph = build_graph()

# ── Digest Cache (SQLite) ─────────────────────────────────────────────────────
CACHE_TTL_HOURS = int(os.getenv("CACHE_TTL_HOURS", "24"))
_CACHE_DB = os.path.join(os.path.dirname(__file__), "digest_cache.db")


def _cache_init():
    """Create the cache table if it doesn't exist."""
    con = sqlite3.connect(_CACHE_DB)
    con.execute(
        "CREATE TABLE IF NOT EXISTS digest_cache ("
        "  cache_key TEXT PRIMARY KEY,"
        "  result TEXT NOT NULL,"
        "  tool_calls TEXT NOT NULL,"
        "  created_at TEXT NOT NULL"
        ")"
    )
    con.commit()
    con.close()


_cache_init()


def _cache_key(topic: str, focus_area: str, time_range: str) -> str:
    """Generate a stable cache key from the request parameters."""
    raw = f"{topic.strip().lower()}|{focus_area}|{time_range}"
    return hashlib.sha256(raw.encode()).hexdigest()


def _cache_get(key: str) -> Optional[Dict[str, Any]]:
    """Return cached digest if it exists and is fresh, else None."""
    con = sqlite3.connect(_CACHE_DB)
    row = con.execute(
        "SELECT result, tool_calls, created_at FROM digest_cache WHERE cache_key = ?", (key,)
    ).fetchone()
    con.close()
    if not row:
        return None
    created = datetime.fromisoformat(row[2])
    if datetime.utcnow() - created > timedelta(hours=CACHE_TTL_HOURS):
        return None  # expired
    return {"result": row[0], "tool_calls": json.loads(row[1])}


def _cache_set(key: str, result: str, tool_calls: List[Dict[str, Any]]):
    """Store a digest result in the cache."""
    con = sqlite3.connect(_CACHE_DB)
    con.execute(
        "INSERT OR REPLACE INTO digest_cache (cache_key, result, tool_calls, created_at) VALUES (?, ?, ?, ?)",
        (key, result, json.dumps(tool_calls), datetime.utcnow().isoformat()),
    )
    con.commit()
    con.close()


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
    """Serve the frontend UI (no-cache so changes show up immediately)."""
    here = os.path.dirname(__file__)
    path = os.path.join(here, "..", "frontend", "index.html")
    if os.path.exists(path):
        return FileResponse(
            path,
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )
    return {"message": "frontend/index.html not found"}


@app.get("/health")
def health():
    """Health check endpoint."""
    return {"status": "healthy", "service": "ai-research-digest"}


@app.post("/research-digest", response_model=ResearchResponse)
def generate_digest(req: ResearchRequest):
    """Generate a research digest for the given topic."""
    # Check cache first
    key = _cache_key(req.topic, req.focus_area or "all", req.time_range or "month")
    cached = _cache_get(key)
    if cached:
        return ResearchResponse(result=cached["result"], tool_calls=cached["tool_calls"])

    state = {
        "messages": [],
        "request": req.model_dump(),
        "tool_calls": [],
    }
    
    out = research_graph.invoke(state)
    result = out.get("final_digest", "Unable to generate digest")
    tool_calls = out.get("tool_calls", [])

    # Store in cache for next time
    _cache_set(key, result, tool_calls)
    
    return ResearchResponse(result=result, tool_calls=tool_calls)


# Human-readable progress labels for each graph node
_NODE_PROGRESS = {
    "paper_finder": {"label": "Searching for papers, patents & news...", "pct": 20},
    "summary": {"label": "Summarising research in plain English...", "pct": 50},
    "proptech": {"label": "Analysing PropTech implications...", "pct": 50},
    "executive_brief": {"label": "Writing executive brief...", "pct": 80},
}


@app.post("/research-digest-stream")
def generate_digest_stream(req: ResearchRequest):
    """Stream progress updates via Server-Sent Events while generating a digest."""
    # Check cache first — if hit, skip the pipeline entirely
    key = _cache_key(req.topic, req.focus_area or "all", req.time_range or "month")
    cached = _cache_get(key)

    def _event_stream():
        # #region agent log
        _dlog("main.py:stream:cache_check", "Cache check at stream start", {"is_cached": cached is not None, "cache_key": key[:16]}, "C")
        # #endregion
        if cached:
            # Instant result from cache
            # #region agent log
            _dlog("main.py:stream:cache_hit", "Serving from CACHE", {"result_preview": cached["result"][:200]}, "C")
            # #endregion
            done_data = json.dumps({"type": "done", "result": cached["result"], "tool_calls": cached["tool_calls"], "cached": True})
            yield f"data: {done_data}\n\n"
            return

        state = {
            "messages": [],
            "request": req.model_dump(),
            "tool_calls": [],
        }

        # Stream node-level events from the graph
        final_digest = "Unable to generate digest"
        tool_calls: List[Dict[str, Any]] = []

        for event in research_graph.stream(state, stream_mode="updates"):
            # event is a dict of {node_name: state_update}
            for node_name, update in event.items():
                progress = _NODE_PROGRESS.get(node_name)
                if progress:
                    sse_data = json.dumps({"type": "progress", "node": node_name, "label": progress["label"], "pct": progress["pct"]})
                    yield f"data: {sse_data}\n\n"

                # Capture final results as they appear
                if update and isinstance(update, dict):
                    if update.get("final_digest"):
                        final_digest = update["final_digest"]
                    if update.get("tool_calls"):
                        tool_calls.extend(update["tool_calls"])

        # Store in cache for next time
        _cache_set(key, final_digest, tool_calls)

        # Send the completed result
        done_data = json.dumps({"type": "done", "result": final_digest, "tool_calls": tool_calls})
        yield f"data: {done_data}\n\n"

    return StreamingResponse(_event_stream(), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
