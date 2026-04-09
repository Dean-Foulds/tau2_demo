# τ²-bench Demo — LLM Reliability Evaluation

A self-contained web app that implements the [τ²-bench](https://github.com/sierra-research/tau2-bench) evaluation framework for measuring LLM agent reliability in customer service scenarios.

## What it does

Runs LLM-vs-LLM agent evaluations across three domains (Airline, Retail, Telecom), streaming live conversations and computing **Pass^k** scores — a metric that reveals true reliability under repeated use, not just single-run accuracy.

```
Pass^k(task) = p^k   where p = single-trial success probability

p = 0.80 → Pass^8 ≈ 17%   (looks fine, is actually brittle)
p = 0.95 → Pass^8 ≈ 66%   (genuinely reliable)
```

## Repo structure

```
tau2_demo/
└── tau2_clean/     Self-contained Flask app
    ├── app.py          Backend: agent loop, tool execution, SSE stream
    ├── templates/
    │   └── index.html  Single-page frontend with live conversation UI
    ├── requirements.txt
    └── run.sh          One-shot launcher script
```

## Quick start

```bash
cd tau2_clean

# Option A — launcher script (auto-installs deps)
bash run.sh

# Option B — manual
pip install -r requirements.txt
python app.py
```

Then open [http://localhost:5001](http://localhost:5001), enter your Anthropic and/or OpenAI API keys, pick models and tasks, and click **Run Evaluation**.

## Differences from the full tau2-bench

| Feature | This demo | sierra-research/tau2-bench |
|---|---|---|
| Database | Mock | Real domain datasets |
| Evaluation | Heuristic scoring | LLM-based evaluation |
| Concurrency | Thread-based | Full async / RL gym |
| Voice mode | No | Yes |

For production evaluation use the full framework.
