# Talent Market Scout Agent

A human-in-the-loop LangGraph agent that turns a hiring request (e.g. "Data Analyst, Bangalore")
into an evidence-backed talent market brief built from real job postings.

> Status: Day 1. Intake, clarifying pause, search plan, tool-calling fetch, dedupe and the
> broaden/retry loop are done. Analysis and the structured brief come next.

## Setup

Requires Python 3.10+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # then add your Anthropic and Adzuna keys
```

## Run

```bash
python -m talent_scout "Data Analyst, Bangalore"   # clear: goes straight through
python -m talent_scout "Engineer, Texas"           # ambiguous: pauses and asks
python -m talent_scout --show-graph                # print the graph as Mermaid
pytest                                              # offline tests (fake LLM + fake API)
```

## Graph (so far)

```mermaid
graph TD;
  START --> intake --> assess_clarity
  assess_clarity -. unclear .-> ask_user -->|resume with answers| intake
  assess_clarity -. clear .-> plan_search --> fetch_agent
  fetch_agent -. tool calls .-> tools -.-> fetch_agent
  fetch_agent -. done .-> collect_postings
  tools -. round cap .-> collect_postings
  collect_postings -. too few, retries left .-> broaden --> fetch_agent
  collect_postings -. enough / retries used up .-> END
```
