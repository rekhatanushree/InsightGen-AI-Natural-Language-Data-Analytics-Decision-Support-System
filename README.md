# InsightGen AI

A starter MCA project for natural-language data analytics and decision support.

## What is included
- CSV / Excel upload and dataset preview
- Dataset profile: rows, columns, numeric columns and missing values
- Natural-language question interface
- Controlled analytical operations using Pandas (the LLM does not execute code)
- Bar-chart output for grouped results
- Optional LLM integration for query planning and explanations

## Requirements
- Python 3.10–3.12 recommended
- Internet connection for installing packages and loading Plotly CDN
- Optional OpenAI API key for LLM features

## Setup on Windows (VS Code terminal / PowerShell)

```powershell
cd InsightGen_AI
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Open `.env` and add your API key to `OPENAI_API_KEY` if you have one. Keep this file private. Without a key, upload and local Pandas analysis still work; the app will show local analysis mode.

Run:

```powershell
python app.py
```

Open http://127.0.0.1:5000

## Try it
Upload a dataset with numeric fields and category fields. Example questions:
- What is the total sales?
- What is the average profit?
- Show top 5 values in product category.
- Show sales grouped by region.

For grouped questions, mention the exact category column name. The starter query planner is deliberately constrained; ambiguous questions may need clearer wording.

## Important academic note
This is a working starter implementation, not a finished research-grade product. Test with your chosen dataset, document actual evaluation results, and do not claim fabricated model accuracy. The LLM proposes a constrained analysis plan; Pandas performs the calculations. Review and extend the operations, tests, authentication, file cleanup, and report export before final submission.

## Suggested next development milestones
1. Add robust schema-aware LLM planning and clarification questions.
2. Add filters, date/time analysis, correlation and anomaly detection.
3. Add chat history and session management.
4. Add PDF / Excel report export.
5. Add automated tests and security hardening.
6. Prepare architecture diagrams, test cases, screenshots and academic documentation.
