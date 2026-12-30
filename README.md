# Local SQL Chatbot

1. Install dependencies: `pip install -r requirements.txt`
2. Put one `.csv` or `.xlsx` data file in this folder, then run `python load_data.py` (or choose a file with `python load_data.py <filename>`).
3. Ensure Ollama is running and install the model with `ollama pull qwen2.5-coder:14b`. Start the app with `uvicorn main:app --reload`, then open http://127.0.0.1:8000.

In chat, you can ask to tag records with more than 5 study hours as `good` and the rest as `poor`. These changes are saved in `database.db`; the original CSV/XLSX file is unchanged.

Attach PNG/JPG/WEBP images or MP4/WEBM videos in chat; uploads are saved locally under `uploads/`. Ask the chatbot to add a media column (for example, `photo_url`) and store the returned `/uploads/...` path in a row. Guardrails use local checks by default; optional Hub validators can be installed with the commands documented at the top of `guardrails_layer.py`.

To remove a column by chat, ask to drop the specific column (for example, `delete the images column from records`). The dedicated `drop_column` tool only removes the named column; arbitrary DDL remains blocked.
