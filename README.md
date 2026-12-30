# TicketSense: Kartly Order-Desk Assistant

TicketSense is a capstone project for the AI Forward Deployed Engineering course. It handles customer support tickets for a fictional Indian online shop, Kartly. An LLM classifies each ticket into one of 13 labels (12 intents and `OTHER`). For four order-related intents, a resolution agent looks up the order, follows Kartly's policy, and decides what to do. Everything is exposed through a FastAPI service.

## What it does

- **Intent classification.** Each ticket gets one of 13 labels, such as `track_order`, `cancel_order`, `get_refund`, or `OTHER`. Three prompt versions were compared (zero-shot, few-shot, and chain-of-thought), and the few-shot version scored best on the development set (29 of 30 correct).
- **Resolution agent.** For `track_order`, `cancel_order`, `get_refund`, and `track_refund`, a tool-using agent works on a copy of the order database. A verification step checks each reply before it is sent.
- **Safe escalation.** Tickets with any other label, tickets the classifier is unsure about, and tickets the agent cannot resolve go to a human with a holding reply.
- **HTTP service.** A FastAPI app with a health check and a ticket endpoint. Each ticket is logged as one JSON line.

## Results

| Measure | Result | Target |
| --- | --- | --- |
| Label accuracy on 60 test tickets (`gpt-oss-20b`) | 0.967 | 0.85 |
| Agent action accuracy on 32 tickets (`gpt-oss-120b`) | 0.906 | 0.80 |
| Unverified facts sent | 0 | 0 |
| Policy violations | 0 | 0 |
| API tests passed | 5 of 5 | all |

The small and the large model were equally accurate at labelling, so the small one is used because it costs about half as much ($0.140 against $0.276 per 1,000 tickets). The agent uses the large model. `main.py` also scored 29 of 32 (0.906) on the same agent tickets.

## Project files

| File | Purpose |
| --- | --- |
| `ReferenceNotebookForTicketsense.ipynb` | The full build, in 12 tasks, from setup through the tests |
| `main.py` | The FastAPI service |
| `evaluate_agent.py` | Runs the 32 agent tickets through `main.py` and prints the accuracy |
| `requirements.txt` | The packages `main.py` needs |
| `.gitignore` | Keeps `.env`, `.venv/` and `__pycache__/` out of the repository |

## Setup

1. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate        # Windows
   source .venv/bin/activate     # macOS/Linux
   ```
2. Install the packages for `main.py`:
   ```bash
   python -m pip install -r requirements.txt
   ```
3. Create a file named `.env` in the project folder with your Groq key:
   ```
   GROQ_API_KEY=your_key_here
   ```
   Never commit this file. The `.gitignore` already excludes it.
4. To run the notebook, open it in VS Code, select the `.venv` interpreter, and run the cells in order from the top. The setup cells (Part 0) install most of what it needs. The charts in Task 5 also need `matplotlib` (`python -m pip install matplotlib`).

## Running the API

From the project folder, with the virtual environment active:

```bash
python -m uvicorn main:app
```

Then open http://127.0.0.1:8000 to try the endpoints. It opens the docs page.

- `GET /healthz` returns `{"status": "ok"}`.
- `POST /tickets` accepts `{"ticket_id": "...", "text": "..."}` and returns the request ID, the intent, the action, the reply, and whether a human is needed.

To measure the agent again (about 10 to 15 minutes on the free tier):

```bash
python evaluate_agent.py
```

## Notes

- The model is accessed through Groq's free tier, which has per-minute and per-day token limits. Long runs may pause, and the API sends a ticket to a human when a limit is reached.
- The order database is a sample, and the project treats 2026-12-08 as today's date.
- Each API ticket works on its own copy of the orders, so a cancellation is not saved after the reply.
- The test sets are small (30 to 60 tickets), so the scores should be confirmed on more tickets before real use.
