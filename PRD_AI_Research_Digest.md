# Product Requirements Document: AI Research Digest for PropTech

**Version:** 1.0  
**Author:** VP of Product  
**Date:** February 2026  
**Status:** Draft

---

## Vision

Empower PropTech leaders to stay ahead of AI innovation by transforming dense research papers into actionable strategic insights — positioning REA Group at the forefront of AI-driven real estate experiences.

---

## Problem Statement

Product and design leaders at property portals face three critical challenges:

1. **Information Overload:** Hundreds of AI papers published weekly; impossible to track what matters
2. **Comprehension Gap:** Research papers are dense, academic, and time-consuming to digest
3. **Translation Gap:** Even when understood, connecting research to commercial property portal opportunities requires deep domain expertise

**Result:** Leadership teams miss strategic opportunities, react slowly to innovation, and lack a shared understanding of emerging AI capabilities.

---

## Target Users

| Persona | Need |
|---------|------|
| **VP of Product** | Strategic implications, competitive advantage, roadmap opportunities |
| **VP of Design** | UX patterns, interaction models, design system implications |
| **Head of Product** | Feature opportunities, technical feasibility signals, team upskilling |

---

## Core Features

### 1. Smart Paper & Patent Discovery
- **Input:** Topic of interest (e.g., "conversational AI", "personalization", "computer vision")
- **Sources:** ArXiv, Google Scholar, AI blogs, industry publications, Google Patents, USPTO
- **Filters:** Recency, citation count, relevance to real estate/portals

### 2. Plain-English Summaries
- 3-bullet TL;DR for each paper
- Key concepts explained without jargon
- Visual diagrams where applicable

### 3. Strategic Implications Engine
For each paper, generate:

| Section | Description |
|---------|-------------|
| **General Implications** | Industry-wide impact, technology maturity, adoption timeline |
| **PropTech Implications** | Specific opportunities for property portals |
| **REA Group Opportunities** | How this could apply to search, listings, buyer/seller experience, agent tools |
| **Commercial Impact** | Revenue potential, cost savings, competitive differentiation |
| **Strategic Recommendation** | Build / Buy / Watch / Ignore with rationale |

### 4. Executive Digest View
- Beautiful, scannable UI with paper cards
- Filter by: Topic, Impact Level, Recommendation Type
- "This Week in AI" summary section

### 5. Leadership Share
- One-click PDF export
- Email digest format
- Slack/Teams integration for sharing highlights

---

## Multi-Agent Architecture

Built on the existing LangGraph framework with four specialized agents:

```
┌─────────────────────────────────────────────────────────────────┐
│                      User Query                                  │
│              (topic, time range, focus area)                     │
└────────────────────────────┬────────────────────────────────────┘
                             │
                ┌────────────▼────────────┐
                │   LangGraph Workflow    │
                │   (Parallel Execution)  │
                └────────────┬────────────┘
                             │
        ┌────────────────────┼────────────────────┐
        │                    │                    │
   ┌────▼─────┐       ┌─────▼──────┐      ┌─────▼──────┐
   │  Paper   │       │  Summary   │      │  PropTech  │
   │  Finder  │       │   Agent    │      │ Translator │
   └────┬─────┘       └─────┬──────┘      └─────┬──────┘
        │                    │                    │
        │ Tools:             │ Tools:             │ Tools:
        │ • arxiv_search     │ • summarize_paper  │ • portal_implications
        │ • scholar_search   │ • extract_concepts │ • commercial_analysis
        │ • patent_search    │ • simplify_jargon  │ • rea_opportunities
        │ • news_search      │                    │
        │                    │                    │
        └────────────────────┼────────────────────┘
                             │
                        ┌────▼─────┐
                        │Executive │
                        │  Brief   │
                        │  Agent   │
                        └────┬─────┘
                             │
                ┌────────────▼────────────┐
                │   Shareable Digest      │
                │   + Strategic Recs      │
                └─────────────────────────┘
```

---

## Success Metrics

| Metric | Target |
|--------|--------|
| Time to insight | < 5 minutes (vs. hours reading papers) |
| Leadership engagement | 80% open rate on weekly digest |
| Strategic actions | 2+ roadmap items influenced per quarter |
| User satisfaction | NPS > 50 |

---

## MVP Scope (Phase 1)

**In Scope:**
- [ ] Paper search by topic (ArXiv + web search)
- [ ] Patent search (Google Patents, USPTO)
- [ ] Plain-English summary generation
- [ ] PropTech implications for each paper
- [ ] Simple card-based UI
- [ ] PDF export for sharing
- [ ] Fortnightly digest refresh

**Out of Scope (Phase 2):**
- Save/bookmark papers
- Personalized recommendations based on reading history
- Slack/Teams bot integration
- Automatic digest emails
- Citation network visualization

---

## Technical Requirements

- **Backend:** FastAPI + LangGraph (existing architecture)
- **LLM:** GPT-4 via OpenAI API
- **Search:** Tavily API for web search, ArXiv API for papers
- **Frontend:** Single-page HTML with Tailwind CSS
- **Deployment:** Render (existing infrastructure)

---

## Decisions

| Question | Decision |
|----------|----------|
| Include patent filings? | **Yes** — Include in Phase 1 for competitive intelligence |
| Refresh frequency? | **Fortnightly** — Every 2 weeks to balance freshness with signal-to-noise |
| Save/bookmark papers? | **Phase 2** — Keep MVP simple, add if users request it |

---

## Next Steps

1. **Validate:** Share PRD with stakeholders for feedback
2. **Design:** Create UI mockups for executive digest view
3. **Build:** Implement Paper Finder Agent as first feature
4. **Test:** Pilot with 5 leadership team members
5. **Iterate:** Refine based on feedback

---

*"The goal isn't just to know what's happening in AI — it's to know what it means for us."*
