# RAG vs TAG CRM Assistant

A simple Streamlit demo that explains the difference between **RAG** and **TAG** using a CRM support assistant.

## About

This app answers customer support questions using two types of data:

- **RAG:** retrieves information from policy documents.
- **TAG:** queries exact data from SQLite database tables.
- **Hybrid:** combines both document knowledge and database facts.

## Example Questions

- What does the EV Charger warranty cover?
- What troubleshooting steps are in the EV Charger installation guide?
- Summarize Shreya's customer activity.
- Is Shreya eligible for a replacement?
- Should Ananya's refund be approved?

## Tech Stack

- Python
- Streamlit
- SQLite
- Pandas
- OpenAI API, optional

## Setup

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the app:

```bash
streamlit run app.py
```

## OpenAI API

The app can run without an OpenAI API key using local fallback logic.

To use OpenAI features, set your API key:

```powershell
$env:OPENAI_API_KEY="your_api_key_here"
```

## Main Files

```text
app.py              Streamlit app
database.py         SQLite database setup
rag.py              Document retrieval logic
tag.py              SQL/TAG logic
router.py           Query routing logic
utils.py            Answer generation helpers
requirements.txt    Python dependencies
```

## Key Idea

RAG is useful for searching documents.

TAG is useful for querying structured tables.

Together, they help build more accurate AI assistants.
