#!/usr/bin/env python3
"""Authenticated web editor and run trigger for video-curator question settings."""

from __future__ import annotations

import hmac
import json
import math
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
  <title>视频评估配置</title>
  <style>
    :root{font:16px system-ui,sans-serif;color:#20242a;background:#f4f6fa}
    *{box-sizing:border-box}body{max-width:1040px;margin:2rem auto;padding:0 1rem}
    h1{margin-bottom:.35rem}h2{font-size:1.15rem;margin:.2rem 0 1rem}
    .hint,.muted{color:#586273}.panel,.question{background:white;border:1px solid #dfe4ec;border-radius:12px;padding:1rem 1.2rem;margin:1rem 0}
    .auth{display:flex;gap:.7rem;align-items:center;flex-wrap:wrap}.auth input{width:min(28rem,100%)}
    label{display:block;font-size:.9rem;font-weight:600;color:#394354}
    input,select,textarea{font:inherit;border:1px solid #cbd3df;border-radius:7px;padding:.65rem;background:white;color:inherit;width:100%;margin-top:.3rem}
    textarea{min-height:6rem;resize:vertical}.yaml-editor{height:65vh;font:14px ui-monospace,monospace}
    button{font:inherit;border:1px solid #c8d1df;border-radius:7px;background:#fff;padding:.62rem .9rem;cursor:pointer;color:#20242a}
    button:hover{background:#f0f4fa}.primary{background:#1769d2;color:white;border-color:#1769d2}.primary:hover{background:#1057b4}
    .danger{color:#a32626}.toolbar,.actions,.card-head,.tabs{display:flex;gap:.55rem;align-items:center;flex-wrap:wrap}
    .toolbar{justify-content:space-between}.card-head{justify-content:space-between;margin-bottom:.8rem}
    .grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.8rem}
    .full{grid-column:1/-1}.criteria{border-top:1px solid #edf0f5;margin-top:1rem;padding-top:.8rem}
    .criterion-row{display:grid;grid-template-columns:minmax(8rem,1fr) minmax(12rem,2fr) minmax(7rem,.7fr) auto;gap:.55rem;align-items:end;margin:.55rem 0}
    .score-row{display:grid;grid-template-columns:1fr auto;gap:.55rem;align-items:end;margin:.55rem 0}
    .tab[aria-pressed="true"]{background:#e8f1ff;border-color:#8bb9f4;color:#0b55ab}
    #status{white-space:pre-wrap;margin:1rem 0;padding:.8rem 1rem;border-radius:8px;background:#edf3fb}
    #status.error{background:#fff0f0;color:#9b1c1c} [hidden]{display:none!important}
    @media(max-width:680px){.grid{grid-template-columns:1fr}.full{grid-column:auto}.criterion-row{grid-template-columns:1fr 1fr}.criterion-row label:nth-child(2){grid-column:1/-1}}
  </style>
</head>
<body>
  <h1>视频评估配置</h1>
  <p class="hint">问题和权重保存在 Google Drive。可使用表单编辑，也可直接编辑 YAML 原文。</p>
  <section class="panel">
    <div class="auth"><label>API key<input id="token" type="password" autocomplete="current-password"></label><button id="load">重新读取配置</button></div>
  </section>
  <section class="panel">
    <div class="toolbar">
      <div class="tabs" role="tablist" aria-label="编辑方式">
        <button class="tab" data-mode="visual" aria-pressed="true">表单编辑</button>
        <button class="tab" data-mode="yaml" aria-pressed="false">YAML 原文</button>
      </div>
      <button id="add-question">＋ 添加问题</button>
    </div>
    <p class="hint">类型可直接输入；评估支持 bool、noul、choice、score。其他自定义类型可保存，但暂不支持启动评估。切换编辑方式时会同步未保存的修改。</p>
    <div id="visual-editor"></div>
    <datalist id="question-type-options">
      <option value="bool"></option><option value="noul"></option>
      <option value="choice"></option><option value="score"></option>
    </datalist>
    <textarea id="yaml-editor" class="yaml-editor" spellcheck="false" aria-label="问题和权重 YAML" hidden></textarea>
    <div class="actions">
      <button id="save" class="primary">保存到 Drive</button>
      <button id="run" class="primary">保存并开始评估</button>
    </div>
  </section>
  <div id="status" role="status"></div>
  <script>
    const token=document.querySelector('#token'), editor=document.querySelector('#yaml-editor');
    const visual=document.querySelector('#visual-editor'), status=document.querySelector('#status');
    let settings={questions:[]}, mode='visual';
    token.value=localStorage.getItem('curator-api-key')||'';
    token.addEventListener('change',()=>localStorage.setItem('curator-api-key',token.value));
    async function api(path,method='GET',body){
      const headers={'Authorization':'Bearer '+token.value};
      if(body!==undefined)headers['Content-Type']=typeof body==='string'?'application/yaml':'application/json';
      const response=await fetch(path,{method,headers,body:body===undefined?undefined:(typeof body==='string'?body:JSON.stringify(body))});
      const data=await response.json().catch(()=>({}));
      if(!response.ok)throw new Error(data.detail||response.statusText);
      return data;
    }
    function showStatus(message,error=false){status.textContent=message;status.classList.toggle('error',error);}
    function node(tag,text){const item=document.createElement(tag);if(text!==undefined)item.textContent=text;return item;}
    function field(title,control,extraClass=''){const wrap=node('label',title);if(extraClass)wrap.className=extraClass;wrap.append(control);return wrap;}
    function input(value,type='text'){const item=node('input');item.type=type;item.value=value??'';return item;}
    function textarea(value){const item=node('textarea');item.value=value??'';return item;}
    function makeDefault(type,key){
      const q={key,type,weight:0,instructions:''};
      if(type==='noul'||type==='bool')q.criteria={true_description:'',false_description:''};
      if(type==='choice'){q.criteria={option_a:'',option_b:''};q.option_values={option_a:0,option_b:1};}
      if(type==='score')q.criteria=['',''];
      return q;
    }
    function render(){
      visual.replaceChildren();
      (settings.questions||[]).forEach((q,index)=>{
        const type=typeof q.type==='string'?q.type:'';
        const card=node('article');card.className='question';card.dataset.index=index;card.dataset.renderedType=type;
        const head=node('div');head.className='card-head';head.append(node('h2','问题 '+(index+1)));
        const remove=node('button','删除问题');remove.type='button';remove.dataset.action='remove-question';remove.className='danger';head.append(remove);card.append(head);
        const grid=node('div');grid.className='grid';
        const key=input(q.key);key.dataset.field='key';grid.append(field('字段 key',key));
        const weight=input(q.weight,'number');weight.step='any';weight.dataset.field='weight';grid.append(field('权重（可为负数）',weight));
        const typeInput=input(type);typeInput.setAttribute('list','question-type-options');typeInput.dataset.field='type';
        grid.append(field('问题类型（可自定义）',typeInput));
        const instructions=textarea(q.instructions);instructions.dataset.field='instructions';grid.append(field('问题说明 / instructions',instructions,'full'));
        card.append(grid);
        const criteria=node('div');criteria.className='criteria';criteria.append(node('strong','判断标准 / criteria'));
        if(type==='noul'||type==='bool'){
          const descriptions=q.criteria&&typeof q.criteria==='object'?q.criteria:{};
          const pair=node('div');pair.className='grid';
          [['true_description','符合时说明'],['false_description','不符合时说明']].forEach(([key,label])=>{const item=textarea(descriptions[key]);item.dataset.criterion=key;pair.append(field(label,item));});
          criteria.append(pair);
        }else if(type==='choice'){
          const values=q.criteria&&typeof q.criteria==='object'&&!Array.isArray(q.criteria)?q.criteria:{};
          Object.entries(values).forEach(([key,description],rowIndex)=>criteria.append(choiceRow(key,description,q.option_values?.[key],rowIndex)));
          const add=node('button','＋ 添加选项');add.type='button';add.dataset.action='add-choice';criteria.append(add);
        }else if(type==='score'){
          const levels=Array.isArray(q.criteria)?q.criteria:[];
          levels.forEach((description,rowIndex)=>criteria.append(scoreRow(description,rowIndex)));
          const add=node('button','＋ 添加评分等级');add.type='button';add.dataset.action='add-score';criteria.append(add);
        }else{
          const value=textarea(JSON.stringify(q.criteria??null,null,2));value.dataset.field='custom-criteria';
          criteria.append(field('自定义 criteria（JSON）',value,'full'));
        }
        card.append(criteria);visual.append(card);
      });
    }
    function choiceRow(key,description,value,index){
      const row=node('div');row.className='criterion-row';row.dataset.optionIndex=index;
      const name=input(key);name.dataset.optionField='key';row.append(field('选项 key',name));
      const detail=input(description);detail.dataset.optionField='description';row.append(field('选项说明',detail));
      const score=input(value??0,'number');score.step='any';score.dataset.optionField='value';row.append(field('选项值',score));
      const remove=node('button','删除');remove.type='button';remove.dataset.action='remove-choice';row.append(remove);return row;
    }
    function scoreRow(description,index){
      const row=node('div');row.className='score-row';row.dataset.levelIndex=index;
      const detail=input(description);detail.dataset.levelField='description';row.append(field('等级 '+(index+1)+' 的说明',detail));
      const remove=node('button','删除');remove.type='button';remove.dataset.action='remove-score';row.append(remove);return row;
    }
    function collectForm(){
      const updated=JSON.parse(JSON.stringify(settings));
      updated.questions=Array.from(visual.querySelectorAll('.question')).map(card=>{
        const index=Number(card.dataset.index),q={...(settings.questions[index]||{})};
        const renderedType=card.dataset.renderedType,selectedType=card.querySelector('[data-field="type"]').value.trim();
        q.key=card.querySelector('[data-field="key"]').value.trim();
        q.weight=Number(card.querySelector('[data-field="weight"]').value);
        q.type=selectedType;q.instructions=card.querySelector('[data-field="instructions"]').value;
        if(renderedType==='noul'||renderedType==='bool'){
          q.criteria={true_description:card.querySelector('[data-criterion="true_description"]').value,false_description:card.querySelector('[data-criterion="false_description"]').value};
          delete q.option_values;
        }else if(renderedType==='choice'){
          q.criteria={};q.option_values={};
          card.querySelectorAll('.criterion-row').forEach(row=>{
            const key=row.querySelector('[data-option-field="key"]').value.trim();
            if(Object.hasOwn(q.criteria,key))throw new Error(q.key+': 选项 key 不能为空且不能重复');
            q.criteria[key]=row.querySelector('[data-option-field="description"]').value;
            q.option_values[key]=Number(row.querySelector('[data-option-field="value"]').value);
          });
        }else if(renderedType==='score'){
          q.criteria=Array.from(card.querySelectorAll('.score-row [data-level-field="description"]'),item=>item.value);
          delete q.option_values;
        }else{
          try{q.criteria=JSON.parse(card.querySelector('[data-field="custom-criteria"]').value);}
          catch(error){throw new Error(q.key+': 自定义 criteria 必须是有效 JSON');}
        }
        return q;
      });
      return updated;
    }
    async function parseYaml(yaml){return (await api('/api/questions/parse','POST',yaml)).document;}
    async function formatYaml(document){return (await api('/api/questions/format','POST',document)).yaml;}
    async function load(){
      if(!token.value){showStatus('请输入 API key 后读取配置。');return;}
      try{const data=await api('/api/questions');editor.value=data.yaml;settings=await parseYaml(data.yaml);render();showStatus('配置已读取。');}
      catch(error){showStatus('读取失败：'+error.message,true);}
    }
    function setMode(next){
      if(next===mode)return;
      try{if(mode==='visual')settings=collectForm();}
      catch(error){showStatus('配置无法同步：'+error.message,true);return;}
      const finish=async()=>{
        if(next==='yaml')editor.value=await formatYaml(settings);
        else{settings=await parseYaml(editor.value);render();}
        mode=next;visual.hidden=mode!=='visual';editor.hidden=mode!=='yaml';
        document.querySelector('#add-question').hidden=mode!=='visual';
        document.querySelectorAll('.tab').forEach(button=>button.setAttribute('aria-pressed',String(button.dataset.mode===mode)));
      };
      finish().catch(error=>showStatus('切换编辑方式失败：'+error.message,true));
    }
    async function currentYaml(){
      if(mode==='visual'){settings=collectForm();return await formatYaml(settings);}
      settings=await parseYaml(editor.value);return editor.value;
    }
    async function save(){
      try{
        const yaml=await currentYaml();await api('/api/questions','PUT',yaml);editor.value=yaml;
        if(mode==='visual')settings=await parseYaml(yaml);
        showStatus('配置已保存到 Google Drive。');return yaml;
      }catch(error){showStatus('保存失败：'+error.message,true);throw error;}
    }
    document.querySelector('#load').onclick=load;
    document.querySelectorAll('.tab').forEach(button=>button.onclick=()=>setMode(button.dataset.mode));
    document.querySelector('#add-question').onclick=()=>{settings=collectForm();settings.questions.push(makeDefault('bool','new_question_'+(settings.questions.length+1)));render();};
    visual.addEventListener('change',event=>{
      if(event.target.matches('[data-field="type"]')){
        const card=event.target.closest('.question'),index=Number(card.dataset.index),previousType=card.dataset.renderedType;
        try{
          settings=collectForm();
          const question=settings.questions[index];
          if(['noul','bool','choice','score'].includes(question.type)&&question.type!==previousType){
            settings.questions[index]={...makeDefault(question.type,question.key),weight:question.weight,instructions:question.instructions};
          }
          render();
        }catch(error){event.target.value=card.dataset.renderedType;showStatus('配置无法同步：'+error.message,true);}
      }
    });
    visual.addEventListener('click',event=>{
      const button=event.target.closest('button[data-action]');if(!button)return;
      const card=button.closest('.question'),index=Number(card.dataset.index),action=button.dataset.action;
      try{settings=collectForm();}
      catch(error){showStatus('配置无法同步：'+error.message,true);return;}
      if(action==='remove-question')settings.questions.splice(index,1);
      else if(action==='add-choice'){const q=settings.questions[index];let n=1,key;do{key='option_'+n++;}while(Object.hasOwn(q.criteria,key));q.criteria[key]='';q.option_values[key]=0;}
      else if(action==='remove-choice'){const q=settings.questions[index],row=button.closest('.criterion-row'),key=row.querySelector('[data-option-field="key"]').value.trim();delete q.criteria[key];delete q.option_values[key];}
      else if(action==='add-score')settings.questions[index].criteria.push('');
      else if(action==='remove-score'){const row=button.closest('.score-row');settings.questions[index].criteria.splice(Number(row.dataset.levelIndex),1);}
      render();
    });
    document.querySelector('#save').onclick=()=>save().catch(()=>{});
    document.querySelector('#run').onclick=async()=>{
      try{const yaml=await save();await api('/api/run','POST',yaml);showStatus('评估请求已提交，等待 Colab 执行。');}
      catch(error){showStatus('启动失败：'+error.message,true);}
    };
    async function refresh(){
      if(!token.value)return;
      try{const s=await api('/api/status');if(s.state==='requested')showStatus('评估请求已提交，等待 Colab 执行…');else if(s.state==='running')showStatus('评估进行中…');else if(s.state==='error')showStatus('评估失败：'+s.error,true);else if(s.state==='done')showStatus('评估完成。\\n结果目录：'+s.results_dir);}
      catch(error){showStatus('状态读取失败：'+error.message,true);}
    }
    setInterval(refresh,3000);if(token.value)load();else showStatus('请输入 API key 后读取配置。');
  </script>
</body>
</html>"""


def validate_questions(document: str, *, for_run: bool = False) -> None:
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
        question_type = question.get("type")
        if not isinstance(question_type, str) or not question_type.strip():
            raise HTTPException(status_code=422, detail=f"{key}: type 必须是非空字符串")
        supported_types = {"bool", "noul", "choice", "score"}
        if for_run and question_type not in supported_types:
            raise HTTPException(
                status_code=422,
                detail=f"{key}: 当前评估器不支持 type {question_type!r}；支持 bool / noul / choice / score",
            )
        if not isinstance(question.get("instructions"), str) or not question["instructions"].strip():
            raise HTTPException(status_code=422, detail=f"{key}: instructions 不能为空")
        try:
            weight = float(question.get("weight", 0))
        except (OverflowError, TypeError, ValueError) as error:
            raise HTTPException(status_code=422, detail=f"{key}: weight 必须是数字") from error
        if not math.isfinite(weight):
            raise HTTPException(status_code=422, detail=f"{key}: weight 必须是有限数字")
        criteria = question.get("criteria")
        if criteria is not None and (
            (question_type in {"noul", "bool", "choice"} and not isinstance(criteria, dict))
            or (question_type == "score" and not isinstance(criteria, list))
        ):
            raise HTTPException(status_code=422, detail=f"{key}: criteria 类型与问题类型不匹配")
        if question_type == "choice" and isinstance(criteria, dict):
            if any(not isinstance(option, str) or not option for option in criteria):
                raise HTTPException(status_code=422, detail=f"{key}: choice criteria 的选项 key 不能为空")
        option_values = question.get("option_values")
        if option_values is not None and not isinstance(option_values, dict):
            raise HTTPException(status_code=422, detail=f"{key}: option_values 必须是对象")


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

    @app.post("/api/questions/parse")
    async def parse_questions(request: Request, authorization: str = Header(default="")):
        authorize(authorization)
        body = await request.body()
        if len(body) > 1024 * 1024:
            raise HTTPException(status_code=413, detail="Question settings exceed 1 MiB")
        try:
            document = body.decode("utf-8")
        except UnicodeDecodeError as error:
            raise HTTPException(status_code=400, detail="Question settings must be UTF-8") from error
        validate_questions(document)
        return {"document": yaml.safe_load(document)}

    @app.post("/api/questions/format")
    async def format_questions(request: Request, authorization: str = Header(default="")):
        authorize(authorization)
        body = await request.body()
        if len(body) > 1024 * 1024:
            raise HTTPException(status_code=413, detail="Question settings exceed 1 MiB")
        try:
            document = json.loads(body)
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise HTTPException(status_code=400, detail="Question settings must be valid JSON") from error
        if not isinstance(document, dict):
            raise HTTPException(status_code=422, detail="Question settings must be an object")
        try:
            formatted = yaml.safe_dump(
                document,
                allow_unicode=True,
                sort_keys=False,
                default_flow_style=False,
            )
        except yaml.YAMLError as error:
            raise HTTPException(status_code=422, detail=f"配置无法转换为 YAML: {error}") from error
        validate_questions(formatted)
        return {"yaml": formatted}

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
        validate_questions(question_settings, for_run=True)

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
