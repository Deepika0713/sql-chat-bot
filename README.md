# Local SQL Chatbot

1. Install dependencies: `pip install -r requirements.txt`
2. Put one `.csv` or `.xlsx` data file in this folder, then run `python load_data.py` (or choose a file with `python load_data.py <filename>`).
3. Ensure Ollama is running and install the model with `ollama pull qwen2.5-coder:14b`. Start the app with `uvicorn main:app --reload`, then open http://127.0.0.1:8000.

In chat, you can ask to tag records with more than 5 study hours as `good` and the rest as `poor`. These changes are saved in `database.db`; the original CSV/XLSX file is unchanged.
