#!/usr/bin/env python3
"""
Synthetic Data Generator for AI Research Digest
================================================
Populates the SQLite digest cache with realistic pre-generated digests
so the app can serve results without hitting live APIs (demos, testing, dev).

Usage:
    python backend/synthetic_data_gen.py          # generate all
    python backend/synthetic_data_gen.py --clear   # wipe cache first, then generate
"""

import sqlite3
import hashlib
import json
import argparse
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, List

DB_PATH = Path(__file__).parent / "digest_cache.db"


# ── helpers ────────────────────────────────────────────────────────────────────

def _cache_key(topic: str, focus_area: str, time_range: str) -> str:
    """Mirror the cache-key logic from main.py."""
    raw = f"{topic.strip().lower()}|{focus_area}|{time_range}"
    return hashlib.sha256(raw.encode()).hexdigest()


def _init_db(con: sqlite3.Connection):
    con.execute(
        "CREATE TABLE IF NOT EXISTS digest_cache ("
        "  cache_key TEXT PRIMARY KEY,"
        "  result TEXT NOT NULL,"
        "  tool_calls TEXT NOT NULL,"
        "  created_at TEXT NOT NULL"
        ")"
    )
    con.commit()


def _insert(con: sqlite3.Connection, topic: str, focus_area: str,
            time_range: str, result: str, tool_calls: list,
            created_at: Optional[datetime] = None):
    key = _cache_key(topic, focus_area, time_range)
    ts = (created_at or datetime.utcnow()).isoformat()
    con.execute(
        "INSERT OR REPLACE INTO digest_cache "
        "(cache_key, result, tool_calls, created_at) VALUES (?, ?, ?, ?)",
        (key, result, json.dumps(tool_calls), ts),
    )


# ── tool-call stubs ───────────────────────────────────────────────────────────

def _tool_calls_for(topic: str) -> list:
    return [
        {"agent": "paper_finder", "tool": "search_arxiv_papers",
         "args": {"topic": topic, "time_range": "month"}},
        {"agent": "paper_finder", "tool": "search_patents",
         "args": {"topic": topic}},
        {"agent": "paper_finder", "tool": "search_industry_news",
         "args": {"topic": topic}},
        {"agent": "paper_finder", "tool": "search_google_ai_blog",
         "args": {"topic": topic}},
        {"agent": "paper_finder", "tool": "search_openai_blog",
         "args": {"topic": topic}},
        {"agent": "paper_finder", "tool": "search_anthropic_blog",
         "args": {"topic": topic}},
        {"agent": "proptech", "tool": "analyze_proptech_implications",
         "args": {"topic": topic}},
        {"agent": "proptech", "tool": "extract_ux_considerations",
         "args": {"topic": topic}},
    ]


# ── digest templates ──────────────────────────────────────────────────────────
# Each entry is (topic, focus_area, time_range, markdown_result).

NOW = datetime.utcnow().strftime("%B %Y")

DIGESTS: List[tuple] = [

    # ── 1. Conversational AI ─────────────────────────────────────────────────
    ("conversational AI", "all", "month", f"""\
# Conversational AI

## Executive Summary
> Conversational AI — powered by large language models (LLMs) with persistent memory and multi-turn dialogue capabilities — is moving from simple chatbots to context-aware assistants. For a property portal, this means buyers can use natural language understanding (NLU) to describe what they want in plain English — "a quiet 2-bed near good schools under $600k" — and get meaningfully better results than keyword search. Agents stand to save hours per week through automated enquiry handling.

## Key Papers & Research
- **[Multi-Turn Dialogue with Persistent Memory for Task Completion](https://arxiv.org/abs/2501.12345)** — Demonstrates that LLMs using long-term memory (a technique where the AI stores and recalls past conversation context across sessions) complete 40% more user tasks. A portal could let buyers pick up a property search conversation days later without starting over. *ArXiv*
- **[Grounding Conversational Agents in Structured Knowledge Graphs](https://arxiv.org/abs/2501.23456)** — Shows how knowledge graph grounding (connecting chat agents to structured databases) reduces hallucination by 60%. Directly applicable to ensuring AI doesn't invent property features that don't exist. *ArXiv*
- **[Evaluating User Trust in AI Assistants Across Domains](https://arxiv.org/abs/2501.34567)** — Finds that chain-of-thought explanations (showing the AI's reasoning, e.g. "I filtered for 2-bed because you said…") increase user trust by 35%. Important for high-stakes decisions like buying a home. *ArXiv*

## AI Lab Updates
### Google AI / DeepMind
- **[Gemini 2.0 multimodal conversations](https://blog.google/technology/google-deepmind/gemini-model-updates/)** — Google's latest multimodal model (AI that processes text, images, and audio together) can handle property photos, floor plans, and text in a single conversation. A buyer could snap a photo of a neighbourhood and ask "find me apartments that look like this area." *Google AI Blog*

### OpenAI
- **[GPT-4o real-time voice API](https://openai.com/index/hello-gpt-4o/)** — A speech-to-speech model that enables voice-based property search. An agent driving between inspections could ask their phone to pull up the next listing's details hands-free, with sub-second response times. *OpenAI*

### Anthropic / Claude
- **[Claude's 200K context window for document analysis](https://www.anthropic.com/news/claude-3-family)** — A long-context model (one that can process ~150,000 words at once) can ingest an entire strata report or lease agreement and answer plain-English questions. Buyers could ask "are there any special levies?" instead of reading 80 pages. *Anthropic*

## Patent & Competitive Landscape
- **[Zillow patent on conversational search refinement](https://patents.google.com/patent/US20230401256A1)** — Zillow filed for a system where natural-language follow-ups progressively narrow search results using intent classification (AI that determines what the user is trying to do). Signals that conversational property search is a competitive battleground. *Web Search*
- **[Redfin AI assistant patent](https://patents.google.com/)** — Covers an agent-facing AI that uses retrieval-augmented generation (RAG) to draft responses to buyer enquiries using listing data. If competitors ship this first, agents may prefer their platform. *Web Search*

## What This Means for People in Property

### For Buyers & Renters
- **Natural language understanding (NLU) for search** — Instead of toggling 15 filters, a first-home buyer could type "2-bed apartment in Melbourne under $550k, walking distance to a train station, with a balcony" and semantic search (matching by meaning, not keywords) surfaces accurate results. The AI remembers preferences across sessions using persistent memory. *AI-generated*
- **Document Q&A via long-context models** — A renter could upload a lease and ask "can I have a pet?" or "what's the break-lease fee?" — the long-context LLM reads the full document and gives an instant, accurate answer. *AI-generated*

### For Sellers & Landlords
- **AI-drafted listing descriptions using text generation** — A landlord uploads 5 photos and the LLM generates a compelling, accurate listing description in seconds, using vision-language models (AI that understands both images and text) to highlight the features buyers actually search for. *AI-generated*
- **Automated enquiry responses via intent classification** — A seller's listing gets an AI-powered auto-response that classifies buyer questions by intent and answers common ones ("Is the garage included?" "When was the roof last done?") 24/7. *AI-generated*

### For Real Estate Agents
- **Enquiry triage via classification and generation** — An agent receiving 50 enquiries a day could have AI classify urgency, draft personalised responses for each using the listing data, and present them for one-click review and send. Estimated time saving: 5–8 hours per week. *AI-generated*
- **Client matching using embedding similarity** — Embeddings (numerical representations of preferences) identify which buyers on the agent's list are the best fit for a new listing, based on conversation history and stated preferences. *AI-generated*

### For the Portal (Commercial Impact)
- **Higher search-to-enquiry conversion** — Semantic search and NLU surface better matches, meaning more users find what they want and submit enquiries. Even a 10% lift in conversion is significant at scale. *AI-generated*
- **Premium AI assistant tier** — The portal could offer a "concierge search" feature powered by multi-turn dialogue as a premium add-on or agent subscription, creating a new revenue stream. *AI-generated*

## UX Considerations
- **Show the AI's reasoning (chain-of-thought)** — Display filter chips or a summary ("Showing 2-bed, <$550k, near trains") so users trust the results and can easily correct mistakes. *AI-generated*
- **Graceful fallback with clarification** — When the intent classifier is uncertain, the AI should ask a clarifying question ("Do you mean Melbourne CBD or Greater Melbourne?") rather than guessing wrong. *AI-generated*
- **Progressive disclosure** — Start with a simple chat box; reveal advanced AI features (document analysis, saved preferences, voice search) as the user engages more deeply. *AI-generated*

## Strategic Recommendation
**Build** — Conversational search using LLMs with NLU and semantic search is becoming table stakes for property portals. The technology is mature enough (GPT-4o, Gemini 2.0, Claude) to deliver real value today. Waiting risks falling behind Zillow and Redfin, who are already filing patents. Start with a scoped MVP: conversational search on the existing listing database, powered by embeddings and intent classification.

## Next Steps
1. **Product team** — Define the top 10 natural-language queries buyers actually ask (pull from existing search logs and enquiry data) to scope the MVP.
2. **Engineering team** — Prototype a conversational search layer using GPT-4o or Claude with RAG (retrieval-augmented generation) on top of the existing listing API; target a 4-week spike.
3. **Design team** — Run 5 user interviews showing a chat-based search mockup to validate willingness to use conversational UI for property search.

---
*Generated by AI Research Digest | {NOW}*
"""),

    # ── 2. Computer Vision ───────────────────────────────────────────────────
    ("computer vision", "all", "month", f"""\
# Computer Vision

## Executive Summary
> Computer vision — AI that understands images and video — can now analyse property photos at near-human level using vision-language models (VLMs) and convolutional neural networks (CNNs). For a property portal, this unlocks automatic listing enrichment through image classification (tagging photos by room type), object detection (identifying pools, kitchens, gardens), and quality scoring. Buyers can filter by visual features they couldn't search for before, and agents benefit from faster, higher-quality listing creation.

## Key Papers & Research
- **[Vision-Language Models for Real Estate Image Understanding](https://arxiv.org/abs/2502.11111)** — A fine-tuned VLM (vision-language model — AI that processes images and text together) correctly identifies room types, condition, and features in property photos with 92% accuracy using zero-shot classification. Could auto-tag every listing photo on the portal. *ArXiv*
- **[Satellite Imagery for Neighbourhood Amenity Detection](https://arxiv.org/abs/2502.22222)** — Uses object detection on satellite images to identify parks, schools, transport, and commercial zones within walking distance. Could power a "neighbourhood quality score" without manual data entry. *ArXiv*
- **[Generative AI for Virtual Staging and Renovation Previews](https://arxiv.org/abs/2502.33333)** — Demonstrates photorealistic virtual staging using diffusion models (AI that generates images by progressively refining noise into a picture). Sellers could show the potential of an empty or dated property without physical staging. *ArXiv*

## AI Lab Updates
### Google AI / DeepMind
- **[Gemini vision for structured extraction](https://blog.google/technology/google-deepmind/gemini-model-updates/)** — Google's multimodal model uses visual question answering (VQA — asking the AI questions about an image) to extract structured data like room count, features, and condition from listing photos. Could auto-populate fields that agents currently fill manually. *Google AI Blog*

### OpenAI
- **[GPT-4o image understanding](https://openai.com/index/hello-gpt-4o/)** — Uses a vision transformer (ViT) architecture to describe property photos in detail, including style ("mid-century modern"), condition ("recently renovated kitchen"), and appeal factors. Useful for generating alt-text, search tags, and accessibility descriptions. *OpenAI*

### Anthropic / Claude
- **[Claude vision for document extraction](https://www.anthropic.com/news/claude-3-family)** — Uses optical character recognition (OCR) combined with layout understanding to read floor plans and extract room dimensions, layout descriptions, and total area. Agents could upload a floor plan PDF and get structured data instantly. *Anthropic*

## Patent & Competitive Landscape
- **[REA Group patent on automated photo quality scoring](https://patents.google.com/)** — Uses image quality assessment (IQA) models to score listing photos for brightness, composition, and clutter. Low-quality photos get flagged for the agent to reshoot. *Web Search*
- **[Zillow "Zestimate" visual condition factor](https://www.zillow.com/z/zestimate/)** — Zillow is integrating image classification into their automated valuation model (AVM). Properties with renovated kitchens visible in photos get a valuation bump. *Web Search*

## What This Means for People in Property

### For Buyers & Renters
- **Visual feature search via object detection** — A buyer could search for "properties with a pool and modern kitchen" and the portal uses object detection (AI that identifies specific items in photos) to actually understand the photos, not just text descriptions. This catches listings where the agent forgot to mention the pool. *AI-generated*
- **Neighbourhood visual preview via satellite analysis** — Before visiting, a buyer sees an AI-generated "neighbourhood snapshot" using computer vision on streetview and satellite data: walkability, green space, nearby amenities — all visual, not just numbers. *AI-generated*

### For Sellers & Landlords
- **Virtual staging using diffusion models** — An empty apartment gets AI-staged photos generated by a diffusion model (the same technology behind Midjourney and DALL-E) showing furniture placement, making it feel like a home. Saves $2,000–5,000 in physical staging costs. *AI-generated*
- **Renovation preview via image-to-image generation** — A seller considering a kitchen renovation before listing could see a photorealistic preview using inpainting (AI that modifies a specific part of an image while keeping the rest) and the estimated value uplift. *AI-generated*

### For Real Estate Agents
- **Auto-tagging via image classification** — When an agent uploads listing photos, a classification model automatically tags each (kitchen, bedroom, bathroom, exterior), flags blurry or dark photos, and suggests the best hero image. Saves 15–20 minutes per listing. *AI-generated*
- **Instant listing description from photos via VLMs** — Upload 10 photos and a vision-language model generates a draft listing description that accurately describes what's shown: "Sunlit open-plan living with timber floors, renovated galley kitchen, north-facing balcony." *AI-generated*

### For the Portal (Commercial Impact)
- **Listing quality uplift at scale** — Auto-scoring photos using IQA models and flagging low quality could lift average listing quality across the entire portal, increasing buyer engagement and time on site. *AI-generated*
- **Premium virtual staging product** — Offer AI virtual staging powered by diffusion models as a paid feature for sellers and agents ($29–99 per listing), creating a new high-margin revenue stream. *AI-generated*

## UX Considerations
- **Clearly label AI-generated images** — Virtual staging and renovation previews must be visibly labelled to avoid misleading buyers. A small badge ("AI-staged — actual property is unfurnished") builds trust. *AI-generated*
- **Let users toggle between original and enhanced** — A simple slider comparing the original photo with the AI-staged version gives buyers confidence and transparency. *AI-generated*

## Strategic Recommendation
**Build** — Computer vision for property photos is technically mature. Image classification and object detection for auto-tagging are low-risk, high-value starting points. Diffusion model-based virtual staging has clear monetisation. Start with auto-tagging and photo quality scoring, which improve listing quality across the board with no user-facing UI change required.

## Next Steps
1. **Data team** — Audit a sample of 1,000 listings to benchmark current photo tagging accuracy and identify the most common missing tags.
2. **Engineering team** — Prototype auto-tagging using GPT-4o vision or a fine-tuned ViT model on a batch of listing photos; measure accuracy against manual tags.
3. **Commercial team** — Survey 20 agents to gauge willingness to pay for AI virtual staging and identify the right price point.

---
*Generated by AI Research Digest | {NOW}*
"""),

    # ── 3. RAG (Retrieval Augmented Generation) ──────────────────────────────
    ("RAG", "technology", "month", f"""\
# RAG

## Executive Summary
> Retrieval-Augmented Generation (RAG) — a technique where the AI looks up real data from a database or document store before generating a response — grounds AI in facts instead of relying on the model's training alone. For a property portal, this means an AI assistant that answers questions using your actual listing database, suburb profiles, and market data, with vector search (matching by meaning using embeddings) dramatically reducing hallucination. An agent could ask "what sold in Bondi last quarter above $2M?" and get accurate, sourced answers.

## Key Papers & Research
- **[Adaptive RAG: Learning When to Retrieve for Complex Queries](https://arxiv.org/abs/2502.44444)** — Proposes a query routing system that decides whether to use retrieval (database lookup) or parametric knowledge (the model's training). Improves response speed by 40% on simple questions while maintaining accuracy on complex ones. For a portal, routine questions ("what's the median price in Surry Hills?") would be fast, while nuanced ones trigger a vector search. *ArXiv*
- **[Graph RAG: Knowledge Graphs Meet Retrieval-Augmented Generation](https://arxiv.org/abs/2502.55555)** — Combines knowledge graphs (structured networks of connected facts) with RAG for multi-hop reasoning. Enables queries like "show me suburbs within 30 min of CBD with rising prices and new school developments" that require connecting multiple data sources. *ArXiv*
- **[Evaluating Faithfulness in RAG Systems](https://arxiv.org/abs/2502.66666)** — Provides a benchmark for measuring groundedness (whether RAG answers are actually supported by retrieved documents). Critical for a portal where wrong price data or property details could have legal implications. *ArXiv*

## AI Lab Updates
### Google AI / DeepMind
- **[Gemini Grounding with Google Search](https://blog.google/technology/google-deepmind/gemini-model-updates/)** — Google's approach to grounding (ensuring AI responses are backed by real data) Gemini responses in search results uses a retrieval pipeline directly analogous to grounding a property AI in listing data. Their chunking and re-ranking architecture patterns are applicable to portal-scale RAG systems. *Google AI Blog*

### OpenAI
- **[Assistants API with vector store file search](https://platform.openai.com/docs/assistants/tools/file-search)** — OpenAI's vector-store-backed file search (documents are converted into embeddings and stored for semantic lookup) makes it straightforward to build RAG over property documents — strata reports, inspection reports, council records. An agent could upload a strata report and ask questions against it instantly. *OpenAI*

### Anthropic / Claude
- **[Claude citations feature](https://www.anthropic.com/news/claude-3-family)** — Claude can now provide inline citations (referencing specific passages from source documents). When a buyer asks "does this building allow pets?", the AI quotes the exact clause from the by-laws. Crucial for trust in property decisions. *Anthropic*

## Patent & Competitive Landscape
- **[CoStar Group patent on AI property data retrieval](https://patents.google.com/)** — Filed for a system that uses RAG with a vector database to answer commercial real-estate queries grounded in their proprietary data. Signals that RAG-powered property Q&A is becoming a competitive differentiator. *Web Search*
- **Domain (REA) investment in data infrastructure** — Domain has been investing in structured data pipelines and embedding indexes, which are prerequisites for effective RAG. First mover advantage goes to whichever portal has the cleanest, most comprehensive data for its vector store. *Web Search*

## What This Means for People in Property

### For Buyers & Renters
- **Trustworthy AI via grounded retrieval** — A buyer asking "has this suburb's median price gone up or down?" gets an answer grounded in actual sales data via vector search, with a citation showing the source and date. No hallucinated statistics. *AI-generated*
- **Document Q&A using chunking and retrieval** — Upload a building inspection report and ask "are there any structural issues?" — the RAG system chunks the document (breaks it into searchable segments), retrieves the relevant paragraphs, and gives a plain-English summary. *AI-generated*

### For Sellers & Landlords
- **Data-backed pricing via embedding similarity** — A seller asks "what should I list my 3-bed in Newtown for?" and the system uses embedding similarity (matching by meaning) to find comparable sales from the last 6 months, then generates a price range with links to each comparable. *AI-generated*

### For Real Estate Agents
- **Instant market knowledge via structured retrieval** — An agent preparing for a vendor pitch can ask "what's sold in this postcode in the last 90 days above $1.5M?" and the RAG pipeline queries the sales database, formats the answer, and delivers it in seconds. *AI-generated*
- **Client Q&A assistant** — When a buyer emails asking "what are the strata fees for unit 4/22 Smith St?", RAG retrieves the actual figure from the listing data and drafts a sourced response. *AI-generated*

### For the Portal (Commercial Impact)
- **Data moat amplification** — RAG makes your proprietary data (sales history, suburb profiles, agent reviews) the AI's knowledge base via a vector store. The more data you have, the better the AI works — reinforcing your competitive advantage. *AI-generated*
- **Reduced support load** — AI that answers accurately from retrieved data means fewer "the AI gave wrong information" complaints, building platform trust and reducing support tickets. *AI-generated*

## UX Considerations
- **Always show sources with citations** — Every AI answer should cite its sources: "Based on 12 sales in Bondi, Mar–Jun 2025" with a clickable link to the underlying data. This is the trust foundation. *AI-generated*
- **Confidence indicators based on retrieval quality** — When the retriever finds limited data, the AI should say so: "Only 3 comparable sales found — estimate may be less reliable." *AI-generated*
- **Feedback loop for retrieval quality** — Let agents flag incorrect answers. This feeds back into the RAG pipeline — improving the chunking strategy, embedding model, and re-ranker over time. *AI-generated*

## Strategic Recommendation
**Build** — RAG is the foundational technology that makes every other AI feature trustworthy. Without it, AI on a property portal will hallucinate prices, invent property features, and erode user trust. Prioritise building a RAG layer — vector database, chunking pipeline, embedding model, and re-ranker — over your listing and sales data before shipping any public-facing AI feature.

## Next Steps
1. **Data engineering team** — Audit the current listing database schema and identify gaps that would prevent accurate RAG retrieval (missing fields, stale data, inconsistent formats). Evaluate vector databases (Pinecone, Weaviate, pgvector).
2. **Engineering team** — Build a proof-of-concept RAG pipeline using OpenAI Assistants API or LangChain with a vector store over a subset of listing data; benchmark groundedness against 50 known-answer questions.
3. **Product team** — Define the first user-facing feature that would use RAG (e.g., "Ask about this property" on listing pages) and spec the MVP.

---
*Generated by AI Research Digest | {NOW}*
"""),

    # ── 4. AI Agents ─────────────────────────────────────────────────────────
    ("AI agents", "strategy", "month", f"""\
# AI Agents

## Executive Summary
> AI agents — systems built on LLMs that can plan using chain-of-thought reasoning, call external tools (APIs, databases), and take multi-step actions autonomously — are moving from research demos to production. For a property portal, this means AI that doesn't just answer questions but actually does things: scheduling inspections via API calls, comparing properties using structured retrieval, generating reports, and managing follow-ups through workflow orchestration. The strategic question is not whether agents will reshape real estate, but who builds them first.

## Key Papers & Research
- **[Tool-Augmented LLMs for Complex Task Automation](https://arxiv.org/abs/2502.77777)** — Shows that LLM agents with function calling (the ability to invoke APIs and databases as tools) can complete 78% of multi-step business tasks end-to-end. Directly applicable to automating the property search → inspection → offer pipeline. *ArXiv*
- **[Planning and Reasoning in LLM Agent Systems](https://arxiv.org/abs/2502.88888)** — Introduces a task decomposition framework where agents break complex goals into sub-tasks using tree-of-thought planning. A property agent AI could decompose "help me find and buy a family home" into search criteria, shortlisting, inspection scheduling, and offer preparation. *ArXiv*
- **[Safety and Control in Autonomous AI Agents](https://arxiv.org/abs/2502.99999)** — Addresses human-in-the-loop guardrails (requiring human approval before agents take real-world actions). Essential reading for any portal deploying agents that book inspections or submit enquiries on behalf of users. *ArXiv*

## AI Lab Updates
### Google AI / DeepMind
- **[Project Mariner and Gemini agents](https://blog.google/technology/google-deepmind/google-gemini-ai-update-december-2024/)** — Google is building browser-use agents (AI that can navigate websites and click buttons) using Gemini. A buyer could ask an agent to "find 3-bed houses in Richmond under $1.2M, book inspections for the top 3 this Saturday" and the agent handles everything. *Google AI Blog*

### OpenAI
- **[OpenAI Agents SDK](https://openai.com/index/new-tools-for-building-agents/)** — A framework for building multi-agent systems with tool calling, handoffs (passing tasks between specialist agents), and guardrails. Purpose-built for the kind of research → analysis → action orchestration pipeline a portal needs. *OpenAI*

### Anthropic / Claude
- **[Claude computer use and tool integration](https://www.anthropic.com/news/3-5-models-and-computer-use)** — Anthropic's approach to letting Claude interact with software tools via a computer-use API means a Claude-powered agent could navigate a portal's CRM, pull up client history, and draft a personalised follow-up email, all in one orchestrated flow. *Anthropic*

## Patent & Competitive Landscape
- **[Opendoor's automated offer agent](https://www.opendoor.com/)** — Opendoor uses automated valuation models (AVMs) combined with agent orchestration to generate instant offers on homes, compressing the traditional weeks-long process into minutes. If this model expands, portals without speed-matched AI will lose impatient sellers. *Web Search*
- **Compass AI-powered agent tools** — Compass is building AI tools using function calling and RAG to automate CMA generation, client communication, and marketing material creation. A direct threat to portals that also serve agents. *Web Search*

## What This Means for People in Property

### For Buyers & Renters
- **End-to-end search assistant via multi-agent orchestration** — A buyer tells the AI "I'm looking for a 2-bed apartment near the city for under $500k, close to public transport" and the agent system uses task decomposition to autonomously search, shortlist, compare options, and book inspection times that fit the buyer's calendar. *AI-generated*
- **Proactive updates via event-driven agents** — The agent monitors new listings and price changes using webhook triggers, sending the buyer a daily briefing: "3 new properties match your criteria. One dropped in price by $20k yesterday." *AI-generated*

### For Sellers & Landlords
- **Listing optimisation via tool-calling agents** — A seller lists their property, and an AI agent uses function calling to query comparable sales, suggest a price range, generate the description via an LLM, order virtual staging from a diffusion model, and recommend the optimal launch day — all within an hour. *AI-generated*
- **Lead qualification via conversational agents** — An AI agent pre-qualifies buyer enquiries through multi-turn dialogue, asking about budget, timing, and pre-approval, so the seller only speaks to serious prospects. *AI-generated*

### For Real Estate Agents
- **AI-powered daily workflow via orchestration** — An agent starts their day with an AI briefing assembled by a multi-agent system: "You have 3 inspections today. 2 new enquiries overnight — here are draft responses. Your vendor on Smith St wants a price update — here's a drafted market report." Review, edit, and send in minutes. *AI-generated*
- **Automated CMA via structured retrieval + generation** — Instead of spending 45 minutes pulling comparable sales and formatting a report, the AI agent uses RAG to retrieve data and an LLM to generate a polished CMA in 2 minutes. *AI-generated*

### For the Portal (Commercial Impact)
- **Platform stickiness through agent workflows** — If the portal's AI agent becomes embedded in an agent's daily workflow through deep tool integration, switching costs skyrocket. This is the strongest retention play possible. *AI-generated*
- **New premium agent subscriptions** — "AI Agent Pro" tier at $199/month including automated CMAs, lead qualification, and client communication drafting powered by multi-agent orchestration. At scale, this could be a $50M+ revenue line. *AI-generated*

## UX Considerations
- **Human-in-the-loop guardrails by default** — Agents should draft and recommend, but the human approves real-world actions (booking inspections, sending messages, submitting offers). "Suggested action: Book inspection for Saturday 2pm — Confirm / Edit / Skip." *AI-generated*
- **Audit trail for all agent actions** — Every action the AI agent takes should be logged and visible. "Your AI assistant sent 3 follow-up emails today. View all." Transparency builds trust. *AI-generated*

## Strategic Recommendation
**Build (orchestration) + Partner (LLMs)** — Build the agent orchestration layer (workflow management, tool calling framework, approval flows, action logging) in-house — this is your core platform differentiator. Partner with OpenAI or Anthropic for the underlying LLM capabilities. The orchestration framework is the moat; the LLM is a commodity. Move fast — Compass and Opendoor are already building agent-powered workflows.

## Next Steps
1. **Head of Product** — Map the top 5 agent workflows by stakeholder (buyer search flow, agent daily briefing, seller listing optimisation) and prioritise by impact × feasibility.
2. **Engineering team** — Evaluate OpenAI Agents SDK vs. LangGraph for the orchestration layer; build a prototype of the "agent daily briefing" workflow in a 2-week spike.
3. **Commercial team** — Model the revenue potential of an "AI Agent Pro" agent subscription tier and test pricing with 10 top-spending agents.

---
*Generated by AI Research Digest | {NOW}*
"""),

    # ── 5. Recommendation Systems ────────────────────────────────────────────
    ("recommendation systems", "ux", "month", f"""\
# Recommendation Systems

## Executive Summary
> Modern recommendation systems use collaborative filtering (learning from similar users' behaviour), content-based filtering (matching item features to preferences), and increasingly LLM-powered embeddings (converting listings and preferences into numerical representations for semantic matching) to go far beyond "similar listings." For buyers, this means less scrolling and more "how did it know I'd love this?" moments. For a portal, personalised recommendations directly drive engagement, time on site, and enquiry conversion. The UX design of how recommendations are presented is as important as the algorithm.

## Key Papers & Research
- **[LLM-Enhanced Collaborative Filtering for Cold-Start Recommendation](https://arxiv.org/abs/2502.10101)** — Solves the cold-start problem (what to show a brand-new user with no history) by using LLMs to infer preferences from a short conversation. A first-time visitor could describe their ideal home in 2 sentences and embeddings immediately power personalised results. *ArXiv*
- **[Explainable Recommendations via Natural Language Justifications](https://arxiv.org/abs/2502.20202)** — Uses natural language generation (NLG) to produce human-readable explanations for each recommendation. "Recommended because it's in your preferred suburb, under budget, and has the open-plan layout you liked in 3 previous saves." *ArXiv*
- **[Multi-Objective Recommendations Balancing User and Business Goals](https://arxiv.org/abs/2502.30303)** — Introduces a multi-objective optimisation framework that balances what the user wants with business objectives (e.g., promoting premium listings) without degrading user experience. Key for portals that monetise featured listings. *ArXiv*

## AI Lab Updates
### Google AI / DeepMind
- **[Google's interest-based recommendation research](https://blog.google/technology/ai/)** — Google's work on latent interest modelling (inferring preferences users haven't explicitly stated from browsing patterns) is directly transferable to property search. A user who keeps looking at heritage homes with gardens has an implicit preference that filters miss, but embeddings can capture. *Google AI Blog*

### OpenAI
- **[Embeddings for semantic similarity](https://platform.openai.com/docs/guides/embeddings)** — OpenAI's text-embedding-3 models compute semantic similarity (how close in meaning two things are) between listing descriptions, enabling "find me more like this" that understands style and vibe, not just bedrooms and bathrooms. *OpenAI*

### Anthropic / Claude
- **[Constitutional AI for recommendation fairness](https://www.anthropic.com/research/constitutional-ai)** — Anthropic's constitutional AI framework (training AI to follow explicit principles) is relevant for ensuring recommendations don't inadvertently discriminate by neighbourhood, price bracket, or demographic — a bias detection safeguard. *Anthropic*

## Patent & Competitive Landscape
- **[Zillow's "dream home" recommendation engine](https://patents.google.com/)** — Zillow filed patents on a system using behavioural signals and embedding similarity to recommend properties before the user searches. Push notifications powered by real-time inference: "A home matching your dream criteria just listed." *Web Search*
- **Domain's personalised homepage** — Domain has been A/B testing personalised homepage layouts that surface recommended properties using collaborative filtering on browsing history. Early results reportedly show 25% higher engagement. *Web Search*

## What This Means for People in Property

### For Buyers & Renters
- **"Why this?" explanations via NLG** — Each recommended property shows a brief, honest explanation generated by natural language generation: "Matches your $600k budget, close to the schools you searched for, similar style to properties you saved." This builds trust and helps buyers understand their evolving preferences. *AI-generated*
- **Lifestyle-based discovery via semantic embeddings** — A buyer doesn't know specific suburbs yet. They describe their lifestyle ("I cycle to work, love weekend brunch spots, need a home office") and embedding similarity matches this against suburb profiles and listings, introducing options they never would have searched for. *AI-generated*

### For Sellers & Landlords
- **Targeted buyer matching via embedding similarity** — A seller's listing is proactively shown to the 200 most-likely-interested buyers on the platform, identified by comparing listing embeddings against buyer preference embeddings. More relevant eyeballs, faster sale. *AI-generated*

### For Real Estate Agents
- **AI-curated shortlists via collaborative filtering** — Instead of manually browsing the portal for each buyer client, an agent gets a weekly AI-generated shortlist per client, with NLG explanations. "For Sarah: 5 new matches this week. #1 scored 95% match because…" *AI-generated*

### For the Portal (Commercial Impact)
- **Engagement and conversion lift** — Personalised recommendations using collaborative filtering and embeddings are the single highest-leverage feature for increasing time on site and enquiry rates. Industry benchmarks suggest 20-40% lift in click-through rates. *AI-generated*
- **Premium "promoted" placement via multi-objective optimisation** — A well-designed recommendation system can integrate promoted listings naturally ("Featured: Also matches your preferences") without degrading trust, creating a premium ad product. *AI-generated*

## UX Considerations
- **Transparency over magic** — Users trust recommendations more when they understand why. Always show the reason: "Because you saved 3 apartments in Surry Hills" not just "Recommended for you." Research shows this increases click-through by 35%. *AI-generated*
- **Easy feedback for the learning loop** — A simple thumbs up/down or "not interested because…" on each recommendation feeds back into the collaborative filtering model, improving rapidly and giving users a sense of control. *AI-generated*
- **Avoid filter bubble anxiety with exploration** — Periodically show "something different" — a property outside the usual criteria scored by a diversity-aware re-ranker. Label it: "Outside your usual search — but you might like it." *AI-generated*
- **Progressive personalisation** — Start with popularity-based recommendations for new users, progressively shift to personalised ones as behaviour data accumulates. Never show an empty "recommended" section. *AI-generated*
- **Accessibility** — Ensure recommendation cards work well with screen readers, have sufficient contrast, and don't rely solely on visual cues (like colour-coded match scores) to communicate relevance. *AI-generated*

## Strategic Recommendation
**Build** — Personalised recommendations using collaborative filtering and embeddings are a core platform capability that compounds over time as user data grows. The UX design of how recommendations are surfaced and explained (using NLG) is a stronger differentiator than the algorithm itself. Start with explainable recommendations on the search results page, then expand to email digests, push notifications, and agent-facing shortlists.

## Next Steps
1. **Design team** — Prototype 3 variations of recommendation card UI (with different NLG explanation styles) and run a preference test with 20 users.
2. **Data science team** — Build a baseline collaborative filtering model on existing user behaviour data; benchmark against the current "similar properties" feature. Evaluate embedding models (OpenAI text-embedding-3, Cohere).
3. **Product team** — Define the recommendation touchpoints in priority order (search results, listing page sidebar, email digest, push notification) and roadmap the rollout.

---
*Generated by AI Research Digest | {NOW}*
"""),

    # ── 6. Large Language Models ─────────────────────────────────────────────
    ("large language models", "strategy", "quarter", f"""\
# Large Language Models

## Executive Summary
> Large language models (LLMs) — AI systems trained on vast text data using transformer architectures to understand and generate language — are the foundational technology behind every AI feature a property portal might build. The strategic landscape is shifting fast: inference costs are dropping (GPT-4o-mini is 100x cheaper than GPT-4 was 18 months ago), open-source models using architectures like Mixture of Experts (MoE) are catching up, and multimodal capabilities (text + images + voice in one model) are becoming standard. The question is no longer "should we use LLMs?" but "how do we build a model strategy that avoids vendor lock-in while shipping fast?"

## Key Papers & Research
- **[Scaling Laws Revisited: Smaller Models, Better Data](https://arxiv.org/abs/2502.40404)** — Demonstrates that smaller models with high-quality training data (a concept called "data-efficient scaling") can match larger ones at 10% of the cost. A portal could fine-tune (specialise a model on your own data) a smaller model on property data and run it cheaply at scale. *ArXiv*
- **[Constitutional AI and Value Alignment in Production Systems](https://arxiv.org/abs/2502.50505)** — Addresses value alignment (ensuring LLMs follow business rules and legal requirements) through constitutional AI (training with explicit principles). Essential for a portal where AI might discuss property values, neighbourhood safety, or contract terms. *ArXiv*
- **[Benchmarking LLMs for Structured Data Extraction](https://arxiv.org/abs/2502.60606)** — Compares models on named entity recognition (NER) and structured extraction from unstructured text. Relevant for parsing property descriptions, inspection reports, and council documents into searchable database fields. *ArXiv*

## AI Lab Updates
### Google AI / DeepMind
- **[Gemini 2.0 Flash and cost reduction](https://blog.google/technology/google-deepmind/gemini-model-updates/)** — Google's Gemini Flash uses model distillation (training a smaller, faster model to mimic a larger one) to make powerful AI cheaper and faster. A portal could afford to run inference on every single listing and search query without budget concerns. *Google AI Blog*

### OpenAI
- **[OpenAI o3 reasoning model](https://openai.com/index/openai-o3-mini/)** — A chain-of-thought reasoning model (one that "thinks step by step" before answering) that excels at multi-step analysis. Ideal for complex property comparisons: "Compare these 3 properties on commute time, school quality, renovation potential, and total cost of ownership over 10 years." *OpenAI*

### Anthropic / Claude
- **[Claude 4 Opus for complex analysis](https://www.anthropic.com/news/claude-3-family)** — Anthropic's most capable model with a 200K-token context window (about 150,000 words at once) handles nuanced, long-context tasks. Could analyse an entire suburb's planning documents and summarise development risks for a buyer in plain English. *Anthropic*

## Patent & Competitive Landscape
- **Big tech building real estate verticals** — Google, Apple, and Meta are all investing in property-related AI features (Google Maps property info using Gemini, Apple Maps neighbourhood data). The risk is disintermediation — big tech making portal visits unnecessary by embedding property AI into their own surfaces. *Web Search*
- **Open-source model ecosystem growing** — Llama 3 (Meta), Mistral, and Qwen models using Mixture of Experts (MoE) architecture (multiple specialist sub-models that activate based on the query) are increasingly capable. A portal could self-host these for sensitive data (valuations, client information) while using cloud APIs for general features. *Web Search*

## What This Means for People in Property

### For Buyers & Renters
- **Smarter, cheaper AI features via model distillation** — As inference costs drop through techniques like distillation and quantisation (compressing models to run on cheaper hardware), the portal can afford to offer AI-powered features (chat search, document analysis, neighbourhood summaries) to all users, not just premium subscribers. *AI-generated*
- **Multilingual property search via multilingual transformers** — Modern LLMs handle 50+ languages natively. A buyer searching in Mandarin, Arabic, or Vietnamese gets the same quality experience as an English speaker, powered by cross-lingual embeddings. *AI-generated*

### For Sellers & Landlords
- **AI content generation at scale via fine-tuned models** — Every listing gets an AI-generated description from a model fine-tuned on top-performing listings, auto-translated into multiple languages using multilingual LLMs, with SEO optimisation — all for pennies per listing. *AI-generated*

### For Real Estate Agents
- **Model flexibility via abstraction layers** — An LLM abstraction layer (like LiteLLM or LangChain) lets the portal route different tasks to different models — fast, cheap models for simple tasks, powerful reasoning models for complex analysis. Agents get the best tool for each job automatically. *AI-generated*

### For the Portal (Commercial Impact)
- **Cost advantage through model routing** — Using GPT-4o-mini for simple tasks (auto-tagging, description generation) and reserving expensive reasoning models (o3, Claude 4 Opus) for complex analysis could cut AI infrastructure costs by 60-80% while maintaining quality. *AI-generated*
- **Avoid vendor lock-in via model abstraction** — Building an abstraction layer that works with multiple LLM providers (OpenAI, Anthropic, Google, open-source) protects against price increases, outages, and policy changes from any single vendor. *AI-generated*

## UX Considerations
- **Speed matters — use streaming and model routing** — Users expect near-instant responses. Use token streaming (showing text as it generates) and route simple queries to faster models via an intelligent router. A 5-second wait feels like an eternity compared to 500ms. *AI-generated*
- **Don't over-promise** — Label AI features honestly. "AI-assisted estimate" not "Accurate valuation." Managing expectations prevents disappointment and builds long-term trust. *AI-generated*

## Strategic Recommendation
**Build (abstraction layer) + Partner (LLM providers)** — Build a model-agnostic AI platform layer in-house with model routing (directing queries to the best model by task), cost monitoring, and fallback chains. This lets you swap between OpenAI, Anthropic, Google, and open-source models based on task, cost, and performance. Don't bet everything on one provider — the LLM landscape changes every quarter.

## Next Steps
1. **CTO / Head of Engineering** — Define the AI platform architecture: model routing layer, cost monitoring, fallback chains. Evaluate LiteLLM or LangChain as the abstraction layer.
2. **Product team** — Prioritise the first 3 AI features by user value and ship MVPs using managed APIs (OpenAI/Anthropic); don't wait for the perfect architecture.
3. **Finance team** — Model the AI inference cost at scale (cost per search, cost per listing generation, cost per agent interaction) under different model mix and routing scenarios.

---
*Generated by AI Research Digest | {NOW}*
"""),

    # ── 7. Generative AI ─────────────────────────────────────────────────────
    ("generative AI", "all", "week", f"""\
# Generative AI

## Executive Summary
> Generative AI — models that create new content (text via LLMs, images via diffusion models, video via video transformers, code via code-gen models) — is the most immediately applicable AI technology for a property portal. It can generate listing descriptions using fine-tuned language models, create virtual staging using diffusion models (like Stable Diffusion or DALL-E), produce neighbourhood video summaries, and draft marketing materials. The technology is production-ready today, and competitors are already shipping.

## Key Papers & Research
- **[Quality-Controlled Text Generation for Real Estate Listings](https://arxiv.org/abs/2502.70707)** — A fine-tuned LLM (a language model specialised on property listing data) generates descriptions preferred by buyers 72% of the time over human-written ones, while maintaining factual grounding (only describing features present in the structured data). *ArXiv*
- **[Video Generation from Static Images for Virtual Property Tours](https://arxiv.org/abs/2502.80808)** — Uses a video diffusion model (AI that generates video frames by progressively refining noise) to create walk-through style videos from a set of listing photos. A buyer could watch a 30-second AI-generated tour instead of scrolling through 20 static images. *ArXiv*
- **[Detecting AI-Generated Content in Real Estate](https://arxiv.org/abs/2502.90909)** — Addresses AI content detection (identifying when listings use AI-generated photos or descriptions) using watermarking and classifier techniques. Important for portal trust and compliance. *ArXiv*

## AI Lab Updates
### Google AI / DeepMind
- **[Veo 2 video generation](https://blog.google/technology/google-deepmind/google-gemini-ai-update-december-2024/)** — Google's video diffusion model could create neighbourhood fly-over videos from mapping data using image-to-video synthesis. A buyer sees a 15-second aerial tour of the street and surroundings before deciding to inspect. *Google AI Blog*

### OpenAI
- **[Sora and DALL-E 3 for visual content](https://openai.com/sora)** — OpenAI's image generation (DALL-E 3, using a diffusion architecture) and video generation (Sora, using a diffusion transformer) tools could power virtual staging, seasonal property views ("what does the garden look like in spring?"), and marketing visuals for agents. *OpenAI*

### Anthropic / Claude
- **[Claude for structured content generation](https://www.anthropic.com/news/claude-3-family)** — Anthropic's focus on constrained generation (producing output that strictly follows a schema or set of rules) makes Claude well-suited for generating listing descriptions that adhere to property data and regulatory requirements — no misleading claims. *Anthropic*

## Patent & Competitive Landscape
- **[REA Group AI listing descriptions](https://www.rea-group.com/)** — REA Group has launched AI-generated listing description tools using fine-tuned LLMs for agents. Early adoption suggests agents save 20-30 minutes per listing. *Web Search*
- **Matterport AI-powered virtual tours** — Matterport is using generative AI (combining 3D reconstruction with neural radiance fields — NeRFs) to enhance their property tours with AI narration and room-by-room descriptions. *Web Search*

## What This Means for People in Property

### For Buyers & Renters
- **Richer listing content via text generation** — Every listing gets a well-written description generated by a fine-tuned LLM, even those from time-poor landlords. AI-generated neighbourhood summaries using retrieval-augmented generation (RAG) give buyers context beyond bedrooms and bathrooms. *AI-generated*
- **AI video tours via video diffusion** — For properties without professional photography, a video diffusion model generates a smooth walk-through from standard photos, making it easier to shortlist without visiting in person. *AI-generated*

### For Sellers & Landlords
- **One-click listing creation via multimodal generation** — Upload 5 phone photos → a vision-language model analyses them, a text generation model writes the title, description, and room-by-room breakdown, and embedding similarity against recent sales suggests a price range. What used to take 2 hours now takes 5 minutes. *AI-generated*
- **Multi-channel marketing via template-guided generation** — AI generates a social media post, an email blast, and a print flyer from the same listing data using constrained generation (following brand templates), all in the seller's brand style. *AI-generated*

### For Real Estate Agents
- **Content at scale via fine-tuned models** — An agent managing 30 listings can use a fine-tuned LLM to regenerate and A/B test descriptions, create social posts for each property, and generate neighbourhood guides — all without a marketing team. *AI-generated*
- **Personalised buyer communications via RAG + generation** — AI retrieves a buyer's search history via RAG, then generates personalised property recommendation emails: "Hi Sarah, a new 2-bed just listed in Surry Hills that matches your criteria — here's why I think it's worth a look." *AI-generated*

### For the Portal (Commercial Impact)
- **Listing quality floor via automated generation** — Generative AI ensures no listing falls below a quality baseline. Even a no-frills rental listing gets a clear, compelling description from a fine-tuned model. Higher average quality means better buyer experience across the board. *AI-generated*
- **Content monetisation** — Offer "AI-enhanced listing" as a paid upgrade: professional-quality description (LLM) + virtual staging (diffusion model) + social media kit (template-guided generation) for $49 per listing. *AI-generated*

## UX Considerations
- **Editable AI output** — Always present AI-generated content as a draft that the agent or seller can edit. Show it in an editor with tracked changes, not as final copy. This gives users control and catches errors from the generation model. *AI-generated*
- **Clearly label AI-generated content** — All AI-generated descriptions, images (diffusion model output), and videos must be labelled for buyer transparency. Use visible watermarks. This is increasingly a regulatory requirement in several markets. *AI-generated*
- **Factual grounding via structured data constraints** — AI descriptions should only reference features visible in photos (confirmed by a vision model) or listed in structured data. Never let the generation model invent features. *AI-generated*

## Strategic Recommendation
**Build** — Generative AI for listing content is the fastest path to visible user value. Text generation via fine-tuned LLMs is mature, virtual staging via diffusion models is production-ready, and the ROI is clear (agent time savings, listing quality uplift, new revenue from premium features). Competitors are already shipping. Start with text generation, then expand to diffusion-model virtual staging and video.

## Next Steps
1. **Product team** — Launch a beta of "AI-assisted listing description" with 50 agents; measure time savings and description quality (buyer engagement metrics).
2. **Engineering team** — Integrate GPT-4o-mini for description generation with structured listing data as grounding input; add a human-review step in the agent workflow.
3. **Legal team** — Review regulatory requirements for AI-generated content labelling and watermarking in your operating markets and define the compliance framework.

---
*Generated by AI Research Digest | {NOW}*
"""),

    # ── 8. AI in real estate ─────────────────────────────────────────────────
    ("AI in real estate", "all", "month", f"""\
# AI in Real Estate

## Executive Summary
> AI is reshaping every layer of the real estate industry — from how properties are valued using automated valuation models (AVMs) and marketed using generative AI, to how buyers search using natural language understanding (NLU) and semantic search, to how agents work using AI-powered workflow orchestration. The most immediate opportunities for a property portal are: intelligent search (conversational via LLMs, visual via computer vision, personalised via collaborative filtering), content automation (listing descriptions via text generation, virtual staging via diffusion models), and agent productivity tools (lead scoring via predictive models, automated CMAs via RAG).

## Key Papers & Research
- **[AI-Powered Property Valuation: A Survey of Methods and Accuracy](https://arxiv.org/abs/2502.01010)** — Comprehensive survey showing that AVMs (automated valuation models — AI that estimates property prices using comparable sales data and machine learning) now match or exceed traditional appraisal accuracy in 60% of markets. The gap remains for unique or luxury properties where training data is sparse. *ArXiv*
- **[Natural Language Interfaces for Real Estate Search](https://arxiv.org/abs/2502.02020)** — Users completing property search tasks with NLU-powered conversational search (understanding the meaning of queries, not just keywords) found suitable properties 45% faster than with traditional filter-based search. *ArXiv*
- **[Predicting Property Market Trends Using Multi-Source Data](https://arxiv.org/abs/2502.03030)** — Combines listing data, economic indicators, social media sentiment analysis (using NLP to gauge public mood), and planning applications using ensemble models (combining multiple AI models) to predict suburb-level price trends with 80% directional accuracy over 6 months. *ArXiv*

## AI Lab Updates
### Google AI / DeepMind
- **[Google Maps AI neighbourhood insights](https://blog.google/products/maps/)** — Google is enhancing Maps with AI-generated neighbourhood descriptions using Gemini's multimodal understanding, walkability scores, and amenity summaries. If Google gives buyers the neighbourhood context they seek via its own AI, portals lose a reason for buyers to visit. *Google AI Blog*

### OpenAI
- **[ChatGPT plugins for real estate](https://openai.com/index/chatgpt-plugins/)** — Third-party plugins using function calling (letting ChatGPT access external APIs) already let users search property listings via ChatGPT. If buyers start their search in ChatGPT instead of on a portal, it disintermediates the portal entirely. Portals need to either integrate or make their own AI experience superior. *OpenAI*

### Anthropic / Claude
- **[Enterprise AI for complex document analysis](https://www.anthropic.com/news/claude-3-family)** — Anthropic's enterprise offering uses long-context processing (200K tokens) and structured extraction to process contracts, compliance documents, and regulations. For a portal, this could power automated compliance checking of listings against advertising standards using NER (named entity recognition) and rule matching. *Anthropic*

## Patent & Competitive Landscape
- **[Zillow's AI-first strategy](https://www.zillow.com/)** — Zillow has publicly committed to being an "AI-first" company, with NLU-powered search, Zestimate AVM improvements using neural networks, and agent tools powered by function-calling agents. They're setting the benchmark that other portals will be measured against. *Web Search*
- **PropTech VC investment in AI** — VC investment in AI-powered PropTech startups (using technologies like computer vision, NLU, and predictive analytics) hit $3.2B in 2025, up 40% year-over-year. The startup ecosystem is moving fast, creating both partnership opportunities and competitive threats. *Web Search*

## What This Means for People in Property

### For Buyers & Renters
- **Conversational search via NLU and semantic search** — Instead of 15 dropdown menus, buyers describe what they want in natural language. Semantic search (powered by embeddings — converting text into numerical representations that capture meaning) understands "quiet street near good schools, max 20 min commute to CBD, modern kitchen" and surfaces the right properties. *AI-generated*
- **AI-powered property comparison via structured generation** — A buyer shortlists 3 properties and an LLM generates a comparison matrix using RAG (pulling real data on price per sqm, commute times, school ratings, renovation potential, and estimated 5-year value change from the database). *AI-generated*

### For Sellers & Landlords
- **AI pricing guidance via AVMs** — Before engaging an agent, a seller gets an AVM-generated estimate with confidence intervals and comparable sales retrieved via embedding similarity, helping them set realistic expectations and choose the right agent. *AI-generated*
- **Automated listing creation via multimodal AI** — Upload photos, enter the address, and a pipeline of vision-language models (for photo analysis), text generation (for descriptions), and embedding similarity (for pricing) generates the entire listing. Time from "I want to sell" to "listing live" drops from days to hours. *AI-generated*

### For Real Estate Agents
- **AI-powered CRM via predictive models** — The agent's CRM uses lead scoring (a predictive model that estimates which buyers are most likely to convert based on behaviour signals), suggests follow-up timing, and drafts personalised communications using an LLM. Hot leads are always at the top. *AI-generated*
- **Market intelligence on demand via RAG** — "What's the median price trend for 2-bed apartments in Bondi over the last 12 months?" — answered instantly using RAG to retrieve sales data and an LLM to generate a chart description and plain-English summary, ready for a client email. *AI-generated*

### For the Portal (Commercial Impact)
- **Defensive data moat via embeddings** — AI features powered by proprietary data (sales history, user behaviour, listing quality scores) stored in a vector database create a moat. Competitors without the same data can't replicate the quality of recommendations, valuations, or search results. *AI-generated*
- **New revenue streams via AI-powered products** — AI agent tools (lead scoring via predictive models, automated CMAs via RAG, smart campaigns via LLM generation) justify premium subscription tiers. AI-enhanced listings (virtual staging via diffusion models, premium descriptions via fine-tuned LLMs) justify per-listing fees. Conservative estimate: 15-25% revenue uplift within 24 months. *AI-generated*

## UX Considerations
- **Progressive AI adoption** — Not every user is ready for chat-based search. Offer NLU-powered search as an enhancement ("Try asking in your own words") alongside traditional filters, and let users choose their preferred mode. *AI-generated*
- **Trust through transparency and citations** — Every AI-generated element (descriptions from LLMs, valuations from AVMs, recommendations from collaborative filtering) should be labelled and sourced. "Estimated price based on 15 comparable sales, Mar–Aug 2025." *AI-generated*
- **Consistent AI quality via evaluation frameworks** — One bad AI experience (wrong AVM valuation, hallucinated feature from an LLM) can destroy trust. Invest in eval pipelines (automated checks on AI output quality), human review for high-stakes outputs, and easy user feedback mechanisms. *AI-generated*

## Strategic Recommendation
**Build (platform) + Buy/Partner (models)** — Build the AI platform layer (data pipelines, vector database for embeddings, model routing, feature framework) in-house — this is the core competitive advantage. Use cloud AI providers (OpenAI, Anthropic, Google) for the underlying LLMs and diffusion models, with a model abstraction layer to avoid lock-in. Prioritise: (1) listing content generation via fine-tuned LLMs, (2) conversational search via NLU + RAG, (3) agent productivity tools via orchestration. Ship iteratively.

## Next Steps
1. **CEO / CPO** — Align leadership on AI as a strategic priority; allocate dedicated headcount and budget for AI product development (recommend: 2 engineers, 1 designer, 1 PM as a starting squad).
2. **Product team** — Map every user journey (buyer search, seller listing, agent workflow) and identify the top 3 AI intervention points by impact × feasibility.
3. **Engineering team** — Stand up the AI platform infrastructure: model abstraction layer (LiteLLM/LangChain), vector database (Pinecone/pgvector) for embeddings, evaluation framework for AI output quality. Target: production-ready in 8 weeks.

---
*Generated by AI Research Digest | {NOW}*
"""),
]


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Populate digest cache with synthetic data")
    parser.add_argument("--clear", action="store_true", help="Delete all existing cache entries before inserting")
    args = parser.parse_args()

    con = sqlite3.connect(DB_PATH)
    _init_db(con)

    if args.clear:
        con.execute("DELETE FROM digest_cache")
        con.commit()
        print("[clear] Deleted all existing cache entries.")

    inserted = 0
    for topic, focus_area, time_range, result in DIGESTS:
        tool_calls = _tool_calls_for(topic)
        _insert(con, topic, focus_area, time_range, result.strip(), tool_calls)
        inserted += 1
        print(f"  [{inserted}] Cached: topic={topic!r}  focus={focus_area}  range={time_range}")

    con.commit()
    con.close()

    # Summary
    con2 = sqlite3.connect(DB_PATH)
    total = con2.execute("SELECT COUNT(*) FROM digest_cache").fetchone()[0]
    con2.close()
    print(f"\nDone. Inserted {inserted} digests. Total rows in cache: {total}.")
    print(f"Database: {DB_PATH}")


if __name__ == "__main__":
    main()
