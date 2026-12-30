# TicketSense: Kartly Order-Desk Assistant

TicketSense is a capstone project for the AI Forward Deployed Engineering course. It handles customer support tickets for a fictional Indian online shop, Kartly. An LLM classifies each ticket into one of 13 intents. For order-related intents, a resolution agent looks up the order, follows Kartly's policy, and decides what to do. Everything is exposed through a FastAPI service.

## What it does

- **Intent classification.** Each ticket is labelled with one of 13 intents, such as `track_order`, `cancel_order`, `get_refund`, or `OTHER`. Three prompt versions were compared (zero-shot, few-shot, and chain-of-thought), and the few-shot version scored best on the development set (28 of 30 correct).
- **Resolution agent.** For `track_order`, `cancel_order`, `get_refund`, and `track_refund`, a tool-using agent works on a copy of the order database. A verification step checks each action before it is sent.
- **Safe escalation.** Anything the classifier is unsure about, and any ticket the agent cannot resolve, is escalated to a human with a holding reply.
- **HTTP service.** A FastAPI app with a health check and a ticket endpoint. Each request is logged as one JSON line.

## Project files

| File | Purpose |
| --- | --- |
| `ReferenceNotebookForTicketsense.ipynb` | The full build, in 12 tasks, from setup through the tests |
| `main.py` | The FastAPI service |
| `ticketsense_task10_checkpoint.json` | Saved model answers from the model comparison run |
| `.gitignore` | Keeps `.env` and `.venv/` out of the repository |

## Setup

1. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate        # Windows
   source .venv/bin/activate     # macOS/Linux
   ```
2. Install the packages listed in the setup cells of the notebook (Part 0).
3. Create a file named `.env` in the project folder with your Groq key:
   ```
   GROQ_API_KEY=your_key_here
   ```
   Never commit this file. The `.gitignore` already excludes it.
4. Open the notebook in VS Code, select the `.venv` interpreter, and run the cells in order from the top.

## Running the API

From the project folder, with the virtual environment active:

```bash
uvicorn main:app --reload
```

Then open http://127.0.0.1:8000/docs to try the endpoints.

- `GET /healthz` returns `{"status": "ok"}`.
- `POST /tickets` accepts `{"ticket_id": "...", "text": "..."}` and returns the request ID, the intent, the action, the reply, and whether a human is needed.

## Notes

- The model is accessed through Groq's free tier, which has per-minute and per-day token limits. Long runs may pause or fall back to escalation when a limit is reached.
- The order database is a sample. Some order dates in it are in the past, so the agent's replies reflect that data.
