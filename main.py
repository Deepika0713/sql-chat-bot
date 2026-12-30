import json
import re
import sqlite3
import threading
import time
import uuid
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

import ollama
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastmcp import Client
from mcp.types import Tool
from pydantic import BaseModel
from starlette.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from guardrails_layer import (
    validate_add_column_request,
    validate_drop_column_request,
    validate_response_output,
    validate_sql_output,
    validate_user_input,
)


MODEL_NAME = "qwen2.5-coder:14b"
MAX_TOOL_TURNS = 4
DATABASE_PATH = Path(__file__).resolve().with_name("database.db")
UPLOADS_DIR = Path(__file__).resolve().with_name("uploads")
UPLOADS_DIR.mkdir(exist_ok=True)
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
ALLOWED_MEDIA_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".webp", ".mp4", ".webm"
}
MAX_ACTIVITY_LOGS = 200
ACTIVITY_LOGS: deque[dict[str, Any]] = deque(maxlen=MAX_ACTIVITY_LOGS)
_LOG_LOCK = threading.Lock()
_SCHEMA_LOCK = threading.Lock()
_PREVIOUS_SCHEMA: dict[str, set[str]] | None = None
app = FastAPI(title="Local SQL Chatbot")
app.mount("/uploads", StaticFiles(directory=UPLOADS_DIR), name="uploads")


@app.post("/upload-media")
async def upload_media(file: UploadFile = File(...)) -> dict[str, str]:
    extension = Path(file.filename or "").suffix.lower()
    if extension not in ALLOWED_MEDIA_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail="Supported media formats: png, jpg, jpeg, webp, mp4, and webm.",
        )

    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Media uploads must be {MAX_UPLOAD_BYTES // (1024 * 1024)} MB or smaller.",
        )
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    filename = f"{uuid.uuid4().hex}{extension}"
    destination = UPLOADS_DIR / filename
    await run_in_threadpool(destination.write_bytes, content)
    media_type = "video" if extension in {".mp4", ".webm"} else "image"
    return {"url": f"/uploads/{filename}", "type": media_type}


class ChatRequest(BaseModel):
    question: str


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Local SQL Chatbot</title>
  <style>
    :root { color-scheme: dark; font-family: Inter, system-ui, sans-serif; background: #0d1118; color: #e7ebf2; }
    * { box-sizing: border-box; }
    body { margin: 0; min-height: 100vh; }
    button, input { font: inherit; }
    button { color: inherit; cursor: pointer; }
    .topbar { height: 64px; display: flex; align-items: center; justify-content: space-between; padding: 0 24px; border-bottom: 1px solid #222a37; background: #111722; }
    .brand { font-size: 1rem; font-weight: 700; letter-spacing: .02em; }
    .model-label { color: #9aa7ba; font-size: .82rem; }
    .layout { display: grid; grid-template-columns: minmax(0, 2fr) minmax(330px, 1fr); gap: 18px; max-width: 1600px; height: calc(100vh - 64px); min-height: 560px; margin: auto; padding: 18px; }
    .chat-panel, .side-panel { min-width: 0; border: 1px solid #252e3d; border-radius: 12px; background: #121823; }
    .chat-panel { display: flex; flex-direction: column; overflow: hidden; }
    .panel-heading { padding: 18px 20px; border-bottom: 1px solid #252e3d; }
    h1, h2 { margin: 0; font-size: 1rem; }
    .chat-subtitle { margin: 5px 0 0; color: #8f9bb0; font-size: .8rem; }
    #chat { flex: 1; display: flex; flex-direction: column; gap: 14px; overflow-y: auto; padding: 20px; }
    .message { max-width: 92%; padding: 13px 15px; border: 1px solid #293344; border-radius: 12px; white-space: pre-wrap; overflow-wrap: anywhere; line-height: 1.5; }
    .user { align-self: flex-end; background: #1c2b40; }
    .assistant { align-self: flex-start; background: #18251f; }
    .telemetry { margin-top: 12px; color: #aab6c6; font-size: .75rem; }
    .sql-entry { margin-top: 8px; }
    .sql { overflow-x: auto; margin: 5px 0 0; padding: 8px; border-radius: 6px; background: #0d131b; color: #ccd5e2; font-size: .75rem; }
    .composer { display: flex; flex-direction: column; gap: 10px; padding: 14px; border-top: 1px solid #252e3d; }
    .composer-row { display: flex; gap: 10px; }
    input { flex: 1; min-width: 0; padding: 12px 14px; border: 1px solid #354155; border-radius: 8px; outline: none; background: #0e141e; color: inherit; }
    input:focus { border-color: #6487ba; }
    .send-button, .refresh-button { padding: 9px 14px; border: 1px solid #3e795a; border-radius: 8px; background: #24583c; }
    .send-button:disabled { opacity: .55; cursor: wait; }
    .attach-button { width: 42px; border: 1px solid #354155; border-radius: 8px; background: #171f2b; font-size: 1.2rem; }
    .attachment-preview { display: flex; flex-wrap: wrap; gap: 8px; }
    .media-chip { display: inline-flex; align-items: center; gap: 7px; max-width: 100%; margin: 3px; padding: 4px; border: 1px solid #354155; border-radius: 10px; background: #111925; color: #cbd8e9; vertical-align: middle; text-decoration: none; }
    .media-chip img { width: 52px; height: 42px; object-fit: cover; border-radius: 7px; }
    .media-chip video, .media-preview-video { max-width: 220px; max-height: 120px; border-radius: 7px; }
    .media-chip-label { overflow: hidden; max-width: 190px; text-overflow: ellipsis; white-space: nowrap; font-size: .74rem; }
    .remove-media { padding: 3px 7px; border: 0; border-radius: 5px; background: #293344; color: #cbd8e9; }
    .media-badge { display: inline-block; margin-left: 5px; padding: 2px 6px; border-radius: 5px; background: #253744; color: #a9d8e8; font-size: .64rem; font-weight: 700; }
    .result-section { margin-top: 12px; overflow-x: auto; }
    .result-table { width: 100%; border-collapse: collapse; font-size: .75rem; }
    .result-table th, .result-table td { padding: 7px; border: 1px solid #2b3545; text-align: left; vertical-align: top; }
    .result-table th { color: #b8c8dc; background: #151e2a; }
    .result-note { color: #8795a9; font-size: .72rem; }
    .guardrail-note { margin-top: 8px; color: #d8b9ff; font-size: .78rem; }
    .sidebar { display: flex; flex-direction: column; gap: 14px; min-height: 0; }
    .side-panel { display: flex; flex-direction: column; overflow: hidden; min-height: 0; }
    .activity-panel { flex: 1.15; }
    .schema-panel { flex: 1; }
    .side-heading { display: flex; align-items: center; justify-content: space-between; gap: 8px; padding: 15px 16px; border-bottom: 1px solid #252e3d; }
    .side-content { overflow: auto; padding: 12px; }
    .filter-row { display: flex; gap: 6px; padding: 10px 12px 0; }
    .filter-button { padding: 5px 9px; border: 1px solid #303b4d; border-radius: 6px; background: #151d29; color: #aeb9c9; font-size: .72rem; }
    .filter-button.active { border-color: #5278a6; background: #1c2c40; color: #e5efff; }
    .log-entry { padding: 10px; border: 1px solid #293344; border-radius: 8px; background: #0f151f; }
    .log-entry + .log-entry, .table-card + .table-card { margin-top: 9px; }
    .log-meta, .table-heading { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
    .log-time, .rows-label { color: #8f9bb0; font-size: .72rem; }
    .operation, .status-badge, .new-badge { display: inline-block; padding: 2px 6px; border-radius: 5px; font-size: .66rem; font-weight: 700; }
    .op-read { background: #203752; color: #a9d0ff; }
    .op-insert { background: #1c3b2b; color: #9fe0b4; }
    .op-update { background: #45371d; color: #f3d18b; }
    .op-delete { background: #472528; color: #ffb0b5; }
    .op-schema { background: #2c3440; color: #c7d1df; }
    .op-error { background: #41252a; color: #ffb0b5; }
    .op-guardrail { background: #35264b; color: #d8b9ff; }
    .status-error { color: #ff9da5; }
    .log-sql { margin: 7px 0 0; color: #c2ccda; white-space: pre-wrap; overflow-wrap: anywhere; font: .72rem/1.45 ui-monospace, monospace; }
    .table-card { padding: 11px; border: 1px solid #293344; border-radius: 8px; background: #0f151f; }
    .table-name { font-weight: 650; font-size: .82rem; }
    .row-count { color: #909db0; font-size: .72rem; }
    .column-list { display: grid; gap: 6px; margin: 10px 0 0; padding: 0; list-style: none; }
    .column-row { display: flex; align-items: center; justify-content: space-between; gap: 8px; color: #c2ccda; font-size: .73rem; }
    .column-type { color: #8391a6; font-family: ui-monospace, monospace; }
    .new-badge { margin-left: 5px; color: #a8e5b9; background: #1d3828; }
    .empty, .panel-error { padding: 16px 8px; color: #8290a3; font-size: .78rem; }
    .panel-error { color: #ff9da5; }
    @media (max-width: 900px) {
      .layout { height: auto; min-height: calc(100vh - 64px); grid-template-columns: 1fr; }
      .chat-panel { min-height: 62vh; }
      .sidebar { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .side-panel { min-height: 320px; }
    }
    @media (max-width: 620px) {
      .topbar { padding: 0 14px; }
      .layout { padding: 10px; gap: 10px; }
      .sidebar { grid-template-columns: 1fr; }
      .side-panel { min-height: 280px; }
      .message { max-width: 100%; }
    }
  </style>
</head>
<body>
  <header class="topbar">
    <div class="brand">Local SQL Chatbot</div>
    <div class="model-label">Ollama · qwen2.5-coder:14b</div>
  </header>
  <div class="layout">
    <main class="chat-panel">
      <div class="panel-heading">
        <h1>Chat with your database</h1>
        <p class="chat-subtitle">Ask questions or request changes to your local SQLite data.</p>
      </div>
      <div id="chat" aria-live="polite"></div>
      <p id="error" class="panel-error" role="alert" hidden></p>
      <form id="form" class="composer">
        <div id="attachment-preview" class="attachment-preview" hidden></div>
        <div class="composer-row">
          <input id="media-file" type="file" accept=".png,.jpg,.jpeg,.webp,.mp4,.webm" hidden>
          <button id="attach-media" class="attach-button" type="button" aria-label="Attach image or video" title="Attach image or video">▧</button>
          <input id="question" name="question" placeholder="Ask about your data..." autocomplete="off" required>
          <button id="send" class="send-button" type="submit">Send</button>
        </div>
      </form>
    </main>
    <aside class="sidebar">
      <section class="side-panel activity-panel">
        <div class="side-heading"><h2>SQL Activity Logs</h2><span id="log-count" class="rows-label"></span></div>
        <div class="filter-row" role="group" aria-label="Filter activity logs">
          <button class="filter-button active" data-filter="all">All</button>
          <button class="filter-button" data-filter="read">Read</button>
          <button class="filter-button" data-filter="write">Write</button>
          <button class="filter-button" data-filter="delete">Delete</button>
          <button class="filter-button" data-filter="guardrail">Guardrail</button>
        </div>
        <div id="logs" class="side-content" aria-live="polite"><div class="empty">Loading activity…</div></div>
      </section>
      <section class="side-panel schema-panel">
        <div class="side-heading">
          <h2>Database Schema Viewer</h2>
          <button id="refresh-schema" class="refresh-button" type="button">Refresh Schema</button>
        </div>
        <div id="schema" class="side-content" aria-live="polite"><div class="empty">Loading schema…</div></div>
      </section>
    </aside>
  </div>
  <script>
    const form = document.querySelector("#form");
    const input = document.querySelector("#question");
    const chat = document.querySelector("#chat");
    const error = document.querySelector("#error");
    const logsPanel = document.querySelector("#logs");
    const schemaPanel = document.querySelector("#schema");
    const fileInput = document.querySelector("#media-file");
    const attachmentPreview = document.querySelector("#attachment-preview");
    let currentFilter = "all";
    let cachedLogs = [];
    let uploadedMedia = [];

    function addMessage(role, text) {
      const element = document.createElement("div");
      element.className = `message ${role}`;
      element.textContent = text;
      chat.append(element);
      return element;
    }

    function appendRichText(parent, value) {
      const text = String(value ?? "");
      const urls = /https?:\/\/[^\s<>"']+|\/uploads\/[A-Za-z0-9._~!$&'()*+,;=@%/-]+/g;
      let position = 0;
      for (const match of text.matchAll(urls)) {
        let url = match[0];
        while (/[.,!?;:)]$/.test(url)) url = url.slice(0, -1);
        if (!url) continue;
        const start = match.index;
        parent.append(document.createTextNode(text.slice(position, start)));
        const pathname = new URL(url, location.origin).pathname.toLowerCase();
        const isVideo = /\.(mp4|webm)$/.test(pathname);
        const isImage = /\.(png|jpe?g|webp|gif)$/.test(pathname);
        if (isVideo) {
          const video = document.createElement("video");
          video.className = "media-preview-video";
          video.controls = true;
          video.preload = "metadata";
          video.src = url;
          video.setAttribute("aria-label", "Video preview");
          parent.append(video);
        } else if (isImage) {
          const link = document.createElement("a");
          link.className = "media-chip";
          link.href = url;
          link.target = "_blank";
          link.rel = "noopener noreferrer";
          const image = document.createElement("img");
          image.src = url;
          image.alt = "Image preview";
          const label = document.createElement("span");
          label.className = "media-chip-label";
          label.textContent = url;
          link.append(image, label);
          parent.append(link);
        } else {
          const link = document.createElement("a");
          link.href = url;
          link.target = "_blank";
          link.rel = "noopener noreferrer";
          link.textContent = url;
          parent.append(link);
        }
        position = start + url.length;
      }
      parent.append(document.createTextNode(text.slice(position)));
    }

    function renderQueryResults(parent, traces) {
      for (const trace of traces || []) {
        if (trace.tool !== "run_sql_query") continue;
        let result;
        try { result = JSON.parse(trace.result); } catch { continue; }
        if (!Array.isArray(result.columns) || !Array.isArray(result.rows) || !result.rows.length) continue;
        const section = document.createElement("section");
        section.className = "result-section";
        const title = document.createElement("div");
        title.className = "result-note";
        title.textContent = `Query results (${result.rows.length} rows${result.rows.length > 25 ? ", first 25 shown" : ""})`;
        const table = document.createElement("table");
        table.className = "result-table";
        const head = document.createElement("thead");
        const headRow = document.createElement("tr");
        for (const column of result.columns) {
          const cell = document.createElement("th");
          cell.textContent = column;
          headRow.append(cell);
        }
        head.append(headRow);
        const body = document.createElement("tbody");
        for (const row of result.rows.slice(0, 25)) {
          const tr = document.createElement("tr");
          for (const value of row) {
            const cell = document.createElement("td");
            appendRichText(cell, value);
            tr.append(cell);
          }
          body.append(tr);
        }
        table.append(head, body);
        section.append(title, table);
        parent.append(section);
      }
    }

    function addAttachmentPreview(media, index) {
      attachmentPreview.hidden = false;
      const chip = document.createElement("div");
      chip.className = "media-chip";
      if (media.type === "image") {
        const image = document.createElement("img");
        image.src = media.url;
        image.alt = "Uploaded image preview";
        chip.append(image);
      } else {
        const video = document.createElement("video");
        video.className = "media-preview-video";
        video.src = media.url;
        video.controls = true;
        video.preload = "metadata";
        chip.append(video);
      }
      const label = document.createElement("span");
      label.className = "media-chip-label";
      label.textContent = media.url;
      const remove = document.createElement("button");
      remove.className = "remove-media";
      remove.type = "button";
      remove.textContent = "×";
      remove.setAttribute("aria-label", "Remove uploaded media");
      remove.addEventListener("click", () => {
        uploadedMedia.splice(index, 1);
        input.value = input.value.replace(`\\nMedia URL: ${media.url}`, "").replace(`Media URL: ${media.url}`, "").trim();
        renderAttachmentPreviews();
      });
      chip.append(label, remove);
      attachmentPreview.append(chip);
    }

    function renderAttachmentPreviews() {
      attachmentPreview.replaceChildren();
      attachmentPreview.hidden = uploadedMedia.length === 0;
      uploadedMedia.forEach(addAttachmentPreview);
    }

    function operationClass(operation, status) {
      if (operation === "GUARDRAIL") return "op-guardrail";
      if (status === "error" || operation === "ERROR") return "op-error";
      return {
        READ: "op-read", INSERT: "op-insert", UPDATE: "op-update",
        DELETE: "op-delete", SCHEMA: "op-schema"
      }[operation] || "op-schema";
    }

    function renderLogs() {
      const filtered = cachedLogs.filter((log) => {
        if (currentFilter === "all") return true;
        if (currentFilter === "read") return log.operation === "READ";
        if (currentFilter === "delete") return log.operation === "DELETE";
        if (currentFilter === "guardrail") return log.operation === "GUARDRAIL";
        return ["INSERT", "UPDATE"].includes(log.operation);
      });
      document.querySelector("#log-count").textContent = `${filtered.length} entries`;
      logsPanel.replaceChildren();
      if (!filtered.length) {
        logsPanel.innerHTML = '<div class="empty">No matching SQL activity yet.</div>';
        return;
      }
      for (const log of filtered) {
        const card = document.createElement("article");
        card.className = "log-entry";
        const meta = document.createElement("div");
        meta.className = "log-meta";
        const left = document.createElement("div");
        const badge = document.createElement("span");
        badge.className = `operation ${operationClass(log.operation, log.status)}`;
        badge.textContent = `[${log.operation}]`;
        const time = document.createElement("span");
        time.className = "log-time";
        time.textContent = ` ${log.timestamp}`;
        left.append(badge, time);
        const rows = document.createElement("span");
        rows.className = `rows-label ${log.status === "error" ? "status-error" : ""}`;
        rows.textContent = log.status === "error" ? "error" :
          `${["READ", "SCHEMA"].includes(log.operation) ? log.rows_affected + " returned" : log.rows_affected + " affected"}`;
        meta.append(left, rows);
        const sql = document.createElement("pre");
        sql.className = "log-sql";
        sql.textContent = log.sql;
        card.append(meta, sql);
        logsPanel.append(card);
      }
    }

    async function refreshLogs() {
      try {
        const response = await fetch("/logs");
        if (!response.ok) throw new Error("Could not load SQL activity.");
        const payload = await response.json();
        cachedLogs = payload.logs;
        renderLogs();
      } catch (exception) {
        logsPanel.innerHTML = "";
        const message = document.createElement("div");
        message.className = "panel-error";
        message.textContent = exception.message;
        logsPanel.append(message);
      }
    }

    async function refreshSchema() {
      try {
        const response = await fetch("/schema");
        if (!response.ok) throw new Error("Could not load database schema.");
        const payload = await response.json();
        schemaPanel.replaceChildren();
        if (!payload.tables.length) {
          schemaPanel.innerHTML = '<div class="empty">No user tables found.</div>';
          return;
        }
        for (const table of payload.tables) {
          const card = document.createElement("article");
          card.className = "table-card";
          const heading = document.createElement("div");
          heading.className = "table-heading";
          const name = document.createElement("span");
          name.className = "table-name";
          name.textContent = table.name;
          if (table.is_new) {
            const badge = document.createElement("span");
            badge.className = "new-badge";
            badge.textContent = "[NEW]";
            name.append(badge);
          }
          const count = document.createElement("span");
          count.className = "row-count";
          count.textContent = `${table.row_count.toLocaleString()} rows`;
          heading.append(name, count);
          const columns = document.createElement("ul");
          columns.className = "column-list";
          for (const column of table.columns) {
            const item = document.createElement("li");
            item.className = "column-row";
            const columnName = document.createElement("span");
            columnName.textContent = column.name;
            if (column.is_new) {
              const badge = document.createElement("span");
              badge.className = "new-badge";
              badge.textContent = "[NEW]";
              columnName.append(badge);
            }
            if (/(image|photo|avatar|video|media)/i.test(column.name)) {
              const badge = document.createElement("span");
              badge.className = "media-badge";
              badge.textContent = "[MEDIA]";
              columnName.append(badge);
            }
            const type = document.createElement("span");
            type.className = "column-type";
            type.textContent = column.type || "—";
            item.append(columnName, type);
            columns.append(item);
          }
          card.append(heading, columns);
          schemaPanel.append(card);
        }
      } catch (exception) {
        schemaPanel.replaceChildren();
        const message = document.createElement("div");
        message.className = "panel-error";
        message.textContent = exception.message;
        schemaPanel.append(message);
      }
    }

    async function refreshSidebar() {
      await refreshSchema();
      await refreshLogs();
    }

    document.querySelectorAll(".filter-button").forEach((button) => {
      button.addEventListener("click", () => {
        document.querySelectorAll(".filter-button").forEach((item) => item.classList.remove("active"));
        button.classList.add("active");
        currentFilter = button.dataset.filter;
        renderLogs();
      });
    });
    document.querySelector("#refresh-schema").addEventListener("click", refreshSchema);
    document.querySelector("#attach-media").addEventListener("click", () => fileInput.click());
    fileInput.addEventListener("change", async () => {
      const file = fileInput.files[0];
      if (!file) return;
      error.hidden = true;
      try {
        const formData = new FormData();
        formData.append("file", file);
        const response = await fetch("/upload-media", { method: "POST", body: formData });
        const result = await response.json();
        if (!response.ok) throw new Error(result.detail || "Media upload failed.");
        uploadedMedia.push(result);
        input.value = `${input.value.trimEnd()}${input.value.trim() ? "\\n" : ""}Media URL: ${result.url}`;
        renderAttachmentPreviews();
      } catch (exception) {
        error.textContent = exception.message;
        error.hidden = false;
      } finally {
        fileInput.value = "";
      }
    });

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const question = input.value.trim();
      if (!question) return;
      error.hidden = true;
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
        const answer = addMessage("assistant", "");
        answer.append(document.createTextNode(""));
        appendRichText(answer, result.answer);
        renderQueryResults(answer, result.tool_traces);
        if (result.guardrail_messages?.length) {
          const notice = document.createElement("div");
          notice.className = "guardrail-note";
          notice.textContent = result.guardrail_messages.join(" ");
          answer.append(notice);
        }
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
        uploadedMedia = [];
        renderAttachmentPreviews();
        await refreshSidebar();
      } catch (exception) {
        error.textContent = exception.message;
        error.hidden = false;
        await refreshSidebar();
      } finally {
        document.querySelector("#send").disabled = false;
        input.focus();
      }
    });

    refreshSidebar();
    window.setInterval(refreshLogs, 5000);
  </script>
</body>
</html>
"""


def _record_activity(
    operation: str,
    sql: str,
    status: str,
    rows_affected: int,
    latency_sec: float,
) -> None:
    entry = {
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "operation": operation,
        "sql": sql,
        "status": status,
        "rows_affected": rows_affected,
        "latency_sec": round(latency_sec, 4),
    }
    with _LOG_LOCK:
        ACTIVITY_LOGS.appendleft(entry)


def _record_tool_activity(
    tool_name: str,
    arguments: dict[str, Any],
    result_text: str,
    latency_sec: float,
) -> None:
    status = (
        "error"
        if result_text.startswith(("SQL error:", "Query rejected:", "Tool error:"))
        else "success"
    )
    try:
        payload = json.loads(result_text)
    except json.JSONDecodeError:
        payload = {}

    if tool_name == "get_schema":
        sample_rows = payload.get("sample_rows", []) if isinstance(payload, dict) else []
        _record_activity(
            "SCHEMA",
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'records'",
            status,
            1 if status == "success" else 0,
            latency_sec,
        )
        _record_activity(
            "SCHEMA",
            "SELECT * FROM records LIMIT 3",
            status,
            len(sample_rows),
            latency_sec,
        )
        return

    statements: list[tuple[str, int]] = []
    sql = arguments.get("sql")
    if isinstance(sql, str):
        rows_affected = 0
        if isinstance(payload, dict):
            if isinstance(payload.get("rows_affected"), int):
                rows_affected = payload["rows_affected"]
            elif isinstance(payload.get("rows"), list):
                rows_affected = len(payload["rows"])
        statements.append((sql, rows_affected))
    elif isinstance(payload, dict):
        executed = payload.get("sql_executed", [])
        if isinstance(executed, str):
            executed = [executed]
        if isinstance(executed, list):
            for statement in executed:
                if isinstance(statement, str):
                    rows_affected = (
                        payload.get("rows_affected", 0)
                        if statement.lstrip().upper().startswith("UPDATE")
                        else 0
                    )
                    if re.search(r"\bDROP\s+COLUMN\b", statement, re.IGNORECASE):
                        rows_affected = 1
                    statements.append((statement, rows_affected))

    if not statements:
        _record_activity(
            "ERROR" if status == "error" else "SCHEMA",
            tool_name,
            status,
            0,
            latency_sec,
        )
        return

    for statement, rows_affected in statements:
        match = re.match(
            r"\s*(SELECT|WITH|INSERT|UPDATE|DELETE|ALTER|CREATE|DROP)\b",
            statement,
            re.IGNORECASE,
        )
        keyword = match.group(1).upper() if match else ""
        operation = {
            "SELECT": "READ",
            "WITH": "READ",
            "INSERT": "INSERT",
            "UPDATE": "UPDATE",
            "DELETE": "DELETE",
            "ALTER": "SCHEMA",
            "CREATE": "SCHEMA",
            "DROP": "SCHEMA",
        }.get(keyword, "ERROR" if status == "error" else "SCHEMA")
        if keyword == "ALTER" and re.search(
            r"\bDROP\s+COLUMN\b",
            statement,
            re.IGNORECASE,
        ):
            operation = "DELETE"
        if status == "error":
            operation = "ERROR"
        _record_activity(operation, statement, status, rows_affected, latency_sec)


def _inspect_database_schema() -> dict[str, Any]:
    global _PREVIOUS_SCHEMA
    current_sql = ""
    try:
        with sqlite3.connect(f"{DATABASE_PATH.as_uri()}?mode=ro", uri=True) as connection:
            current_sql = (
                "SELECT name FROM sqlite_master "
                "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
            started_at = time.perf_counter()
            table_names = [row[0] for row in connection.execute(current_sql)]
            _record_activity(
                "SCHEMA",
                current_sql,
                "success",
                len(table_names),
                time.perf_counter() - started_at,
            )
            current_schema: dict[str, set[str]] = {}
            tables = []
            for table_name in table_names:
                escaped_name = table_name.replace('"', '""')
                current_sql = f'PRAGMA table_info("{escaped_name}")'
                started_at = time.perf_counter()
                column_rows = connection.execute(current_sql).fetchall()
                _record_activity(
                    "SCHEMA",
                    current_sql,
                    "success",
                    len(column_rows),
                    time.perf_counter() - started_at,
                )
                columns = [
                    {"name": row[1], "type": row[2] or ""}
                    for row in column_rows
                ]
                current_schema[table_name] = {column["name"] for column in columns}
                current_sql = f'SELECT COUNT(*) FROM "{escaped_name}"'
                started_at = time.perf_counter()
                row_count = connection.execute(current_sql).fetchone()[0]
                _record_activity(
                    "SCHEMA",
                    current_sql,
                    "success",
                    1,
                    time.perf_counter() - started_at,
                )
                tables.append(
                    {
                        "name": table_name,
                        "row_count": row_count,
                        "columns": columns,
                    }
                )

        with _SCHEMA_LOCK:
            previous_schema = _PREVIOUS_SCHEMA
            for table in tables:
                previous_columns = (
                    previous_schema.get(table["name"], set())
                    if previous_schema is not None
                    else current_schema[table["name"]]
                )
                table["is_new"] = (
                    previous_schema is not None and table["name"] not in previous_schema
                )
                for column in table["columns"]:
                    column["is_new"] = (
                        previous_schema is not None
                        and column["name"] not in previous_columns
                    )
            _PREVIOUS_SCHEMA = current_schema

        return {"tables": tables}
    except sqlite3.Error as exc:
        _record_activity(
            "ERROR",
            current_sql or "Open database.db in read-only mode",
            "error",
            0,
            0,
        )
        raise HTTPException(
            status_code=500,
            detail=f"Could not inspect database schema: {exc}",
        ) from exc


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


def _parse_content_tool_calls(content: str) -> list[tuple[str, dict[str, Any]]]:
    blocks = re.findall(
        r"```(?:json)?\s*(.*?)\s*```",
        content,
        flags=re.DOTALL | re.IGNORECASE,
    )
    candidates = blocks or [content.strip()]
    parsed_calls = []
    decoder = json.JSONDecoder()
    for candidate in candidates:
        position = 0
        while position < len(candidate):
            start = candidate.find("{", position)
            if start < 0:
                break
            try:
                payload, end = decoder.raw_decode(candidate, start)
            except json.JSONDecodeError:
                position = start + 1
                continue
            position = end
            if not isinstance(payload, dict):
                continue
            name = payload.get("name")
            arguments = payload.get("arguments")
            if isinstance(name, str) and isinstance(arguments, dict):
                parsed_calls.append((name, arguments))
    return parsed_calls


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


@app.get("/logs")
async def get_logs() -> dict[str, Any]:
    with _LOG_LOCK:
        logs = list(ACTIVITY_LOGS)
    return {"logs": logs, "limit": MAX_ACTIVITY_LOGS}


@app.get("/schema")
async def get_database_schema() -> dict[str, Any]:
    return _inspect_database_schema()


@app.post("/chat")
async def chat(request: ChatRequest) -> dict[str, Any]:
    question = request.question.strip()
    started_at = time.perf_counter()
    input_is_valid, input_reason = validate_user_input(question)
    if not input_is_valid:
        latency_sec = time.perf_counter() - started_at
        _record_activity(
            "GUARDRAIL",
            f"User prompt blocked: {input_reason}",
            "error",
            0,
            latency_sec,
        )
        return {
            "answer": f"Request blocked by guardrails: {input_reason}",
            "model": MODEL_NAME,
            "total_tokens": 0,
            "latency_seconds": round(latency_sec, 3),
            "sql_queries": [],
            "tool_traces": [],
            "guardrail_messages": [input_reason],
        }

    total_tokens = 0
    tool_traces: list[dict[str, Any]] = []
    sql_queries: list[dict[str, str]] = []
    guardrail_messages: list[str] = []

    async with Client(Path(__file__).resolve().with_name("mcp_server.py")) as client:
        tools = await client.list_tools()
        schema_started = time.perf_counter()
        schema_result = await client.call_tool("get_schema")
        schema_text = _tool_result_text(schema_result)
        _record_tool_activity(
            "get_schema",
            {},
            schema_text,
            time.perf_counter() - schema_started,
        )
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
                    "returns an error. Use add_column for new columns, with TEXT "
                    "for image/video URLs or /uploads paths. When media is uploaded, "
                    "store its exact /uploads/... URL in the requested TEXT column. "
                    "Treat media URLs as plain text paths: never convert them to "
                    "Markdown links in SQL. If a user gives a path, quote that exact "
                    "path as the SQL text value. "
                    "For a request to delete or drop another column, call "
                    "drop_column with its exact table_name and column_name; never "
                    "send ALTER TABLE as SQL. "
                    "Keep answers concise.\n\n"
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
                parsed_calls = _parse_content_tool_calls(assistant_message.content or "")
                if not parsed_calls:
                    answer = assistant_message.content or ""
                    break
                normalized_calls = parsed_calls
                assistant_turn = {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {
                                "name": tool_name,
                                "arguments": arguments,
                            },
                        }
                        for tool_name, arguments in normalized_calls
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
                guardrail_error = ""
                if tool_name in {"run_sql_query", "execute_write_query"}:
                    sql = arguments.get("sql")
                    if not isinstance(sql, str):
                        guardrail_error = "SQL tool call did not provide a SQL string."
                    else:
                        is_valid, sanitized_sql, reason = validate_sql_output(sql)
                        if is_valid:
                            first_keyword = re.match(
                                r"\s*([A-Za-z]+)", sanitized_sql
                            )
                            keyword = first_keyword.group(1).upper() if first_keyword else ""
                            allowed_for_tool = (
                                {"SELECT", "WITH"}
                                if tool_name == "run_sql_query"
                                else {"INSERT", "UPDATE", "DELETE"}
                            )
                            if keyword not in allowed_for_tool:
                                guardrail_error = (
                                    f"{tool_name} cannot execute {keyword or 'this'} statement."
                                )
                            else:
                                arguments["sql"] = sanitized_sql
                                sql_queries.append(
                                    {
                                        "type": "READ"
                                        if tool_name == "run_sql_query"
                                        else "WRITE",
                                        "sql": sanitized_sql,
                                    }
                                )
                        else:
                            guardrail_error = reason
                elif tool_name == "add_column":
                    table_name = arguments.get("table_name")
                    column_name = arguments.get("column_name")
                    column_type = arguments.get("column_type", "TEXT")
                    if not all(
                        isinstance(value, str)
                        for value in (table_name, column_name, column_type)
                    ):
                        guardrail_error = "add_column requires string table, column, and type values."
                    else:
                        valid_add, reason = validate_add_column_request(
                            table_name,
                            column_name,
                            column_type,
                        )
                        if not valid_add:
                            guardrail_error = reason
                elif tool_name == "drop_column":
                    table_name = arguments.get("table_name")
                    column_name = arguments.get("column_name")
                    if not isinstance(table_name, str) or not isinstance(column_name, str):
                        guardrail_error = "drop_column requires string table_name and column_name values."
                    else:
                        valid_drop, reason = validate_drop_column_request(
                            table_name,
                            column_name,
                        )
                        if not valid_drop:
                            guardrail_error = reason

                if guardrail_error:
                    guardrail_messages.append(guardrail_error)
                    result_text = f"Guardrail blocked tool call: {guardrail_error}"
                    _record_activity(
                        "GUARDRAIL",
                        f"{tool_name} blocked: {guardrail_error}",
                        "error",
                        0,
                        0,
                    )
                elif tool_name not in {tool.name for tool in tools}:
                    result_text = f"Tool error: unknown tool '{tool_name}'."
                    _record_tool_activity(
                        tool_name,
                        arguments,
                        result_text,
                        0,
                    )
                else:
                    tool_started = time.perf_counter()
                    try:
                        tool_result = await client.call_tool(tool_name, arguments)
                        result_text = _tool_result_text(tool_result)
                    except Exception as exc:
                        elapsed = time.perf_counter() - tool_started
                        sql = arguments.get("sql")
                        _record_activity(
                            "ERROR",
                            sql if isinstance(sql, str) else tool_name,
                            "error",
                            0,
                            elapsed,
                        )
                        raise
                    _record_tool_activity(
                        tool_name,
                        arguments,
                        result_text,
                        time.perf_counter() - tool_started,
                    )
                    if tool_name in {
                        "add_column",
                        "drop_column",
                        "tag_records_by_study_hours",
                        "drop_tag_as_hours_column",
                    }:
                        try:
                            write_result = json.loads(result_text)
                        except json.JSONDecodeError:
                            write_result = {}
                        if isinstance(write_result, dict):
                            statements = write_result.get("sql_executed", [])
                            if isinstance(statements, str):
                                statements = [statements]
                            if isinstance(statements, list):
                                sql_queries.extend(
                                    {"type": "WRITE", "sql": statement}
                                    for statement in statements
                                    if isinstance(statement, str)
                                )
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

    response_is_valid, response_reason = validate_response_output(answer)
    if not response_is_valid:
        guardrail_messages.append(response_reason)
        _record_activity(
            "GUARDRAIL",
            f"Assistant response blocked: {response_reason}",
            "error",
            0,
            time.perf_counter() - started_at,
        )
        answer = f"Response blocked by guardrails: {response_reason}"

    return {
        "answer": answer,
        "model": MODEL_NAME,
        "total_tokens": total_tokens,
        "latency_seconds": round(time.perf_counter() - started_at, 3),
        "sql_queries": sql_queries,
        "tool_traces": tool_traces,
        "guardrail_messages": guardrail_messages,
    }
