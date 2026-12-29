import json
import re
import time
from pathlib import Path
from typing import Any

import ollama
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastmcp import Client
from mcp.types import Tool
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool


MODEL_NAME = "qwen2.5-coder:14b"
MAX_TOOL_TURNS = 4
app = FastAPI(title="Local SQL Chatbot")


class ChatRequest(BaseModel):
    question: str


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Local SQL Chatbot</title>
  <style>
    :root { color-scheme: dark; font-family: system-ui, sans-serif; }
    body { margin: 0; background: #10131a; color: #e8eaf0; }
    main { width: min(850px, calc(100% - 32px)); margin: 40px auto; }
    h1 { font-size: 1.5rem; }
    #chat { display: grid; gap: 16px; margin: 24px 0; }
    .message { padding: 14px 16px; border-radius: 12px; white-space: pre-wrap; overflow-wrap: anywhere; }
    .user { background: #222a38; }
    .assistant { background: #19241f; }
    .telemetry { margin-top: 12px; color: #aab6ad; font-size: .8rem; }
    .sql { margin-top: 8px; padding: 8px; background: #111915; border-radius: 6px; }
    .sql-entry { margin-top: 8px; }
    .badge { display: inline-block; padding: 2px 6px; border-radius: 4px; font-size: .7rem; font-weight: 700; }
    .badge.read { color: #b8d5ff; background: #26374f; }
    .badge.write { color: #f4d39a; background: #49391f; }
    .sql-list .sql { margin-top: 4px; }
    form { display: flex; gap: 10px; }
    input { flex: 1; min-width: 0; padding: 12px; color: inherit; background: #191e28; border: 1px solid #394253; border-radius: 8px; }
    button { padding: 0 18px; color: white; background: #39775a; border: 0; border-radius: 8px; cursor: pointer; }
    button:disabled { opacity: .6; cursor: wait; }
    #error { color: #ff9e9e; }
  </style>
</head>
<body>
  <main>
    <h1>Local SQL Chatbot</h1>
    <p>Model: qwen2.5-coder:14b</p>
    <div id="chat" aria-live="polite"></div>
    <p id="error" role="alert"></p>
    <form id="form">
      <input id="question" name="question" placeholder="Ask about your data..." autocomplete="off" required>
      <button id="send" type="submit">Send</button>
    </form>
  </main>
  <script>
    const form = document.querySelector("#form");
    const input = document.querySelector("#question");
    const chat = document.querySelector("#chat");
    const error = document.querySelector("#error");

    function addMessage(role, text) {
      const element = document.createElement("div");
      element.className = `message ${role}`;
      element.textContent = text;
      chat.append(element);
      return element;
    }

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const question = input.value.trim();
      if (!question) return;
      error.textContent = "";
      addMessage("user", question);
      input.value = "";
      document.querySelector("#send").disabled = true;
      try {
        const response = await fetch("/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question })
        });
        const result = await response.json();
        if (!response.ok) throw new Error(result.detail || "Chat request failed.");
        const answer = addMessage("assistant", result.answer);
        const telemetry = document.createElement("div");
        telemetry.className = "telemetry";
        telemetry.textContent =
          `Model: ${result.model} | Total tokens: ${result.total_tokens} | Latency: ${result.latency_seconds}s`;
        answer.append(telemetry);
        const sqlList = document.createElement("div");
        sqlList.className = "sql-list";
        sqlList.textContent = "SQL executed:";
        if (!result.sql_queries.length) {
          sqlList.append(document.createTextNode(" None"));
        } else {
          for (const query of result.sql_queries) {
            const entry = document.createElement("div");
            entry.className = "sql-entry";
            const badge = document.createElement("span");
            badge.className = `badge ${query.type.toLowerCase()}`;
            badge.textContent = `[${query.type}]`;
            const statement = document.createElement("pre");
            statement.className = "sql";
            statement.textContent = query.sql;
            entry.append(badge, statement);
            sqlList.append(entry);
          }
        }
        telemetry.append(sqlList);
      } catch (exception) {
        error.textContent = exception.message;
      } finally {
        document.querySelector("#send").disabled = false;
        input.focus();
      }
    });
  </script>
</body>
</html>
"""


def _to_ollama_tools(tools: list[Tool]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.input_schema,
            },
        }
        for tool in tools
    ]


def _tool_result_text(result: Any) -> str:
    if isinstance(result.data, str):
        return result.data
    if result.data is not None:
        return json.dumps(result.data, default=str)
    return "\n".join(
        content.text
        for content in result.content
        if hasattr(content, "text")
    )


def _parse_content_tool_call(content: str) -> tuple[str, dict[str, Any]] | None:
    content = content.strip()
    fenced_json = re.fullmatch(
        r"```(?:json)?\s*(.*?)\s*```",
        content,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if fenced_json:
        content = fenced_json.group(1)
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None

    name = payload.get("name")
    arguments = payload.get("arguments")
    if not isinstance(name, str) or not isinstance(arguments, dict):
        return None
    return name, arguments


async def _chat_with_ollama(
    messages: list[Any],
    tools: list[dict[str, Any]] | None = None,
) -> Any:
    options = {"temperature": 0.0}
    if tools is None:
        return await run_in_threadpool(
            ollama.chat,
            model=MODEL_NAME,
            messages=messages,
            options=options,
        )
    return await run_in_threadpool(
        ollama.chat,
        model=MODEL_NAME,
        messages=messages,
        tools=tools,
        options=options,
    )


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    return HTMLResponse(HTML_PAGE)


@app.post("/chat")
async def chat(request: ChatRequest) -> dict[str, Any]:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    started_at = time.perf_counter()
    total_tokens = 0
    tool_traces: list[dict[str, Any]] = []
    sql_queries: list[dict[str, str]] = []

    async with Client(Path(__file__).resolve().with_name("mcp_server.py")) as client:
        tools = await client.list_tools()
        schema_result = await client.call_tool("get_schema")
        schema_text = _tool_result_text(schema_result)
        tool_traces.append(
            {"tool": "get_schema", "arguments": {}, "result": schema_text}
        )

        messages: list[Any] = [
            {
                "role": "system",
                "content": (
                    "Answer questions using only the SQLite table records. The schema "
                    "and sample rows are provided below; call get_schema first if exact "
                    "column names or constraints are not known. Use run_sql_query for "
                    "reading or counting data. Use execute_write_query for inserting, "
                    "updating, or deleting rows, and report clearly how many rows were "
                    "affected based on its result. For requests to classify rows by "
                    "study_hours_per_day into tag_as_hours, use "
                    "tag_records_by_study_hours; it safely adds the column if needed, "
                    "sets values above 5 to good and all other values to poor. Never "
                    "display raw JSON tool calls; after tools return, summarize their "
                    "results in plain language. "
                    "Only issue SELECT or WITH queries through run_sql_query. If a "
                    "query returns an error, correct it and try again. For a request "
                    "to remove the tag_as_hours column, call "
                    "drop_tag_as_hours_column; never send ALTER TABLE through "
                    "execute_write_query. Never claim a write succeeded if the tool "
                    "returns an error. Keep answers concise.\n\n"
                    f"Database schema and sample rows:\n{schema_text}"
                ),
            },
            {"role": "user", "content": question},
        ]
        ollama_tools = _to_ollama_tools(tools)
        answer = ""
        needs_final_answer = False

        for _ in range(MAX_TOOL_TURNS):
            response = await _chat_with_ollama(messages, ollama_tools)
            total_tokens += (response.prompt_eval_count or 0) + (response.eval_count or 0)
            assistant_message = response.message
            calls = assistant_message.tool_calls or []
            assistant_turn: Any = assistant_message
            if not calls:
                parsed_call = _parse_content_tool_call(assistant_message.content or "")
                if parsed_call is None:
                    answer = assistant_message.content or ""
                    break
                normalized_calls = [parsed_call]
                assistant_turn = {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {
                                "name": parsed_call[0],
                                "arguments": parsed_call[1],
                            },
                        }
                    ],
                }
            else:
                normalized_calls = [
                    (call.function.name, call.function.arguments) for call in calls
                ]

            messages.append(assistant_turn)
            for tool_name, arguments in normalized_calls:
                if not isinstance(arguments, dict):
                    arguments = {}
                if tool_name in {"run_sql_query", "execute_write_query"} and isinstance(
                    arguments.get("sql"), str
                ):
                    sql_queries.append(
                        {
                            "type": "WRITE" if tool_name == "execute_write_query" else "READ",
                            "sql": arguments["sql"],
                        }
                    )

                if tool_name not in {tool.name for tool in tools}:
                    result_text = f"Tool error: unknown tool '{tool_name}'."
                else:
                    tool_result = await client.call_tool(tool_name, arguments)
                    result_text = _tool_result_text(tool_result)
                if tool_name == "tag_records_by_study_hours":
                    try:
                        tag_result = json.loads(result_text)
                    except json.JSONDecodeError:
                        tag_result = {}
                    if isinstance(tag_result, dict):
                        for statement in tag_result.get("sql_executed", []):
                            if isinstance(statement, str):
                                sql_queries.append({"type": "WRITE", "sql": statement})
                if tool_name == "drop_tag_as_hours_column":
                    try:
                        drop_result = json.loads(result_text)
                    except json.JSONDecodeError:
                        drop_result = {}
                    if isinstance(drop_result, dict):
                        statement = drop_result.get("sql_executed")
                        if isinstance(statement, str):
                            sql_queries.append({"type": "WRITE", "sql": statement})
                tool_traces.append(
                    {"tool": tool_name, "arguments": arguments, "result": result_text}
                )
                messages.append(
                    {"role": "tool", "tool_name": tool_name, "content": result_text}
                )
            needs_final_answer = True

        if needs_final_answer and not answer:
            response = await _chat_with_ollama(messages)
            total_tokens += (response.prompt_eval_count or 0) + (response.eval_count or 0)
            answer = response.message.content or ""

    return {
        "answer": answer,
        "model": MODEL_NAME,
        "total_tokens": total_tokens,
        "latency_seconds": round(time.perf_counter() - started_at, 3),
        "sql_queries": sql_queries,
        "tool_traces": tool_traces,
    }
