# AI Research Digest for PropTech

A multi-agent system that transforms dense AI research papers and patents into strategic insights for property portal leadership teams.

## Features

- **Paper & Patent Discovery**: Search ArXiv, Google Scholar, and patent databases for relevant AI research
- **Plain-English Summaries**: Convert academic jargon into clear, actionable insights
- **PropTech Lens**: Extract specific implications for property portals and PropTech companies
- **Executive Briefs**: Generate shareable digests for leadership teams

## Architecture

Built with LangGraph, this system uses four specialized agents:

1. **Paper Finder Agent** - Discovers relevant papers and patents
2. **Summary Agent** - Creates plain-English summaries
3. **PropTech Translator Agent** - Extracts property portal implications
4. **Executive Brief Agent** - Synthesizes everything into a shareable format

## Quick Start

1. **Install dependencies**
```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. **Configure environment**
```bash
# Create backend/.env with:
OPENAI_API_KEY=your-key-here
TAVILY_API_KEY=your-tavily-key  # Optional, for web search
```

3. **Run the app**
```bash
cd ..
./start.sh
```

4. **Open in browser**
- http://localhost:8000

## API

- `POST /research-digest` - Generate a research digest
  ```json
  {
    "topic": "conversational AI",
    "focus_area": "technology",
    "time_range": "month"
  }
  ```

## Deployment

This project includes `render.yaml` for easy deployment to Render.

## Built For

Product & Design leaders staying ahead of AI innovation in PropTech.
