#!/usr/bin/env python3
"""Authenticated web editor and run trigger for video-curator question settings."""

from __future__ import annotations

import hmac
import json
import threading
from pathlib import Path

import yaml
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse


PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>视频决策配置</title>
  <style>
    body{font:16px system-ui,sans-serif;max-width:1000px;margin:2rem auto;padding:0 1rem;background:#f6f7f9;color:#20242a}
    textarea{box-sizing:border-box;width:100%;height:65vh;font:14px ui-monospace,monospace;padding:1rem}
    input{padding:.7rem;width:min(28rem,90%)}button{padding:.7rem 1rem;margin:.5rem .5rem .5rem 0;cursor:pointer}
    #status{white-space:pre-wrap;margin:1rem 0}.hint{color:#555}
  </style>
</head>
<body>
  <h1>视频决策配置</h1>
  <p class="hint">问题/权重保存在 Google Drive。输入 Colab 显示的 API key 后即可编辑并启动一轮评估。</p>
  <label>API key <input id="token" type="password" autocomplete="current-password"></label>
  <p><button id="load">读取 Drive 设置</button></p>
  <textarea id="settings" spellcheck="false" aria-label="问题和权重 YAML"></textarea>
  <p><button id="save">保存到 Drive</button><button id="run">保存并执行评估</button></p>
  <div id="status" role="status"></div>
  <script>
    const token=document.querySelector('#token'), editor=document.querySelector('#settings'), status=document.querySelector('#status');
    token.value=localStorage.getItem('curator-api-key')||'';
    token.addEventListener('change',()=>localStorage.setItem('curator-api-key',token.value));
    async function api(path,method='GET',body){
      const response=await fetch(path,{method,headers:{'Authorization':'Bearer '+token.value,...(body?{'Content-Type':'application/yaml'}:{})},body});
      const data=await response.json();
      if(!response.ok)throw new Error(data.detail||response.statusText);
      return data;
    }
    async function load(){try{const data=await api('/api/questions');editor.value=data.yaml;status.textContent='设置已读取。';}catch(e){status.textContent='读取失败：'+e.message;}}
    async function save(){try{await api('/api/questions','PUT',editor.value);status.textContent='已保存到 Google Drive。';}catch(e){status.textContent='保存失败：'+e.message;throw e;}}
    document.querySelector('#load').onclick=load;
    document.querySelector('#save').onclick=()=>save().catch(()=>{});
    document.querySelector('#run').onclick=async()=>{try{await save();await api('/api/run','POST',editor.value);status.textContent='评估请求已提交，等待 Colab 执行。';}catch(e){status.textContent='启动失败：'+e.message;}};
    async function refresh(){try{const s=await api('/api/status');if(s.state==='requested')status.textContent='评估请求已提交，等待 Colab 执行…';else if(s.state==='running')status.textContent='评估进行中…';else if(s.state==='error')status.textContent='评估失败：'+s.error;else if(s.state==='done')status.textContent='评估完成。\\n结果目录：'+s.results_dir;}catch(e){}}
    setInterval(refresh,3000);load();
  </script>
</body>
</html>"""


def validate_questions(document: str) -> None:
    try:
        data = yaml.safe_load(document)
    except yaml.YAMLError as error:
        raise HTTPException(status_code=422, detail=f"YAML 格式错误: {error}") from error
    questions = data.get("questions") if isinstance(data, dict) else None
    if not isinstance(questions, list) or not questions:
        raise HTTPException(status_code=422, detail="必须提供非空 questions 列表")
    keys = set()
    for index, question in enumerate(questions):
        if not isinstance(question, dict):
            raise HTTPException(status_code=422, detail=f"第 {index + 1} 个问题必须是对象")
        key = question.get("key")
        if not isinstance(key, str) or not key or key in keys:
            raise HTTPException(status_code=422, detail=f"第 {index + 1} 个问题 key 无效或重复")
        keys.add(key)
        if question.get("type") not in {"noul", "choice", "score"}:
            raise HTTPException(status_code=422, detail=f"{key}: type 必须为 noul / choice / score")
        if not isinstance(question.get("instructions"), str) or not question["instructions"].strip():
            raise HTTPException(status_code=422, detail=f"{key}: instructions 不能为空")
        try:
            float(question.get("weight", 0))
        except (TypeError, ValueError) as error:
            raise HTTPException(status_code=422, detail=f"{key}: weight 必须是数字") from error


def create_app(
    questions_path: Path,
    persistent_questions_path: Path,
    api_key: str,
) -> FastAPI:
    app = FastAPI(title="Video curator decision settings")
    state = {
        "state": "idle",
        "results_dir": None,
        "error": None,
        "question_settings": None,
    }
    state_lock = threading.Lock()
    settings_lock = threading.Lock()
    active_questions_path = questions_path

    def authorize(authorization: str) -> None:
        scheme, _, supplied = authorization.partition(" ")
        if scheme.lower() != "bearer" or not hmac.compare_digest(supplied, api_key):
            raise HTTPException(status_code=401, detail="Invalid bearer token")

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return PAGE

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/api/questions")
    async def get_questions(authorization: str = Header(default="")):
        authorize(authorization)
        with settings_lock:
            return {"yaml": active_questions_path.read_text(encoding="utf-8")}

    @app.put("/api/questions")
    async def save_questions(request: Request, authorization: str = Header(default="")):
        authorize(authorization)
        body = await request.body()
        if len(body) > 1024 * 1024:
            raise HTTPException(status_code=413, detail="Question settings exceed 1 MiB")
        try:
            document = body.decode("utf-8")
        except UnicodeDecodeError as error:
            raise HTTPException(status_code=400, detail="Question settings must be UTF-8") from error
        validate_questions(document)
        persistent_questions_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = persistent_questions_path.with_name(
            persistent_questions_path.name + ".tmp"
        )
        with settings_lock:
            temp_path.write_text(document, encoding="utf-8")
            temp_path.replace(persistent_questions_path)
            nonlocal active_questions_path
            active_questions_path = persistent_questions_path
        return {"saved": True}

    @app.post("/api/run")
    async def start_run(request: Request, authorization: str = Header(default="")):
        authorize(authorization)
        body = await request.body()
        if len(body) > 1024 * 1024:
            raise HTTPException(status_code=413, detail="Question settings exceed 1 MiB")
        try:
            question_settings = body.decode("utf-8")
        except UnicodeDecodeError as error:
            raise HTTPException(status_code=400, detail="Question settings must be UTF-8") from error
        validate_questions(question_settings)

        with settings_lock:
            if not persistent_questions_path.is_file():
                raise HTTPException(
                    status_code=409,
                    detail="请先将问题/权重配置保存到 Drive 后再执行",
                )
            saved_settings = persistent_questions_path.read_text(encoding="utf-8")
            if saved_settings != question_settings:
                raise HTTPException(
                    status_code=409,
                    detail="配置已变化，请先保存到 Drive 后再执行",
                )
        with state_lock:
            if state["state"] in {"requested", "running"}:
                raise HTTPException(status_code=409, detail="评估请求已提交或正在运行")
            state.update(
                state="requested",
                results_dir=None,
                error=None,
                question_settings=question_settings,
            )
        return {"started": True}

    @app.get("/api/status")
    async def get_status(authorization: str = Header(default="")):
        authorize(authorization)
        with state_lock:
            return dict(state)

    @app.post("/api/run/start")
    async def begin_run(authorization: str = Header(default="")):
        authorize(authorization)
        with state_lock:
            if state["state"] != "requested":
                raise HTTPException(status_code=409, detail="没有待执行的评估请求")
            state.update(state="running", results_dir=None, error=None)
        return {"started": True}

    @app.post("/api/run/finish")
    async def finish_run(request: Request, authorization: str = Header(default="")):
        authorize(authorization)
        try:
            result = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise HTTPException(status_code=400, detail="Invalid JSON body") from error
        if not isinstance(result, dict) or result.get("state") not in {"done", "error"}:
            raise HTTPException(status_code=422, detail="state must be done or error")
        if result["state"] == "done":
            results_dir = result.get("results_dir")
            if not isinstance(results_dir, str) or not results_dir:
                raise HTTPException(status_code=422, detail="results_dir is required")
            update = {"state": "done", "results_dir": results_dir, "error": None}
        else:
            error = result.get("error")
            if not isinstance(error, str) or not error:
                raise HTTPException(status_code=422, detail="error is required")
            update = {"state": "error", "results_dir": None, "error": error}
        with state_lock:
            if state["state"] != "running":
                raise HTTPException(status_code=409, detail="当前没有正在运行的评估")
            state.update(**update, question_settings=None)
        return {"finished": True}

    return app
