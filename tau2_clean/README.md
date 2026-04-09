# τ²-bench Demo

A self-contained demo application implementing the τ²-bench evaluation framework.
Runs real LLM-vs-LLM agent evaluations across customer service domains, streaming
conversations live and computing Pass^k reliability scores.

## What it does

Implements the core τ²-bench loop:
- **Agent LLM** plays a customer service agent with tools + policy
- **User Simulator LLM** plays an adversarial or cooperative customer  
- Conversations run for k trials per task
- **Pass^k** scores measure reliability (not just single-run accuracy)

## Domains

| Domain   | Tasks | Tools |
|----------|-------|-------|
| ✈️ Airline  | 5     | 5     |
| 🛍️ Retail   | 4     | 5     |
| 📡 Telecom  | 3     | 5     |

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the app
python app.py

# 3. Open browser
open http://localhost:5001
```

## Usage

1. Enter your **Anthropic** and/or **OpenAI** API keys in the sidebar
2. Choose your **Agent model** (the one being evaluated)
3. Choose your **User Simulator** model (generates adversarial users)
4. Select a **domain** and **tasks**
5. Set number of **trials (k)** — more trials = more reliable Pass^k estimate
6. Click **Run Evaluation**

## The Pass^k Metric

```
Pass^k(task) = p^k
```

Where `p` = probability of success on a single trial.

- `p = 0.80` → `Pass^8 ≈ 17%` (looks fine, is actually brittle)
- `p = 0.95` → `Pass^8 ≈ 66%` (genuinely reliable)

The gap between Pass¹ and Pass^k reveals true reliability under repeated use.

## Architecture

```
app.py                  Flask backend
  ├── DOMAINS           Policy, tools, tasks for each domain  
  ├── run_agent_turn()  Calls agent LLM with tools
  ├── run_user_turn()   Calls user simulator LLM
  ├── execute_tool()    Simulates tool responses (mock DB)
  ├── evaluate_outcome()Scores agent on task success
  └── /api/stream/      SSE stream for real-time UI updates

templates/index.html    Single-page frontend
  ├── Sidebar           Config panel (keys, models, tasks)
  ├── Workspace         Live conversation threads
  └── Results panel     Pass^k scores + charts
```

## Extending

**Add a domain:** Add a new key to `DOMAINS` with `policy`, `tools`, `tasks`.

**Add real tools:** Replace `execute_tool()` with real API calls.

**Add real tasks:** Replace `MOCK_DB` and task definitions with your actual data.

**Increase concurrency:** The backend is thread-based; add asyncio or celery for scale.

## Differences from sierra-research/tau2-bench

This demo:
- Uses a mock database instead of real domain datasets
- Runs synchronously per task (original supports concurrency)
- Scores heuristically (original uses LLM-based evaluation)
- Has no voice mode or RL gym interface

For production evaluation, use the full [tau2-bench](https://github.com/sierra-research/tau2-bench) framework.
