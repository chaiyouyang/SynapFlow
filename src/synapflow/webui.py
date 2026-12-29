"""FastAPI server & embedded Chinese single-page WebUI for SynapFlow Phase 3."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from synapflow.checkpoint import CheckpointValidationError
from synapflow.runtime import BusyError


class ModeRequest(BaseModel):
    mode: str = Field(..., pattern="^(A|B|C)$")


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None
    mode: str | None = None
    max_new_tokens: int = 128


class ClearRequest(BaseModel):
    session_id: str | None = None


class ClosedBookRequest(BaseModel):
    question: str
    mode: str = "C"
    expected: str | None = None
    scope: str | None = None
    fact_key: str | None = None


class LearnRequest(BaseModel):
    scope: str
    fact_key: str
    new_value: str
    op: str = "set"
    old_value: str | None = None
    event_id: str | None = None
    strategy: str = "template_plus_anchor"
    use_dev_gate: bool = False


class RollbackRequest(BaseModel):
    version_id: str


def create_app(runtime: Any) -> FastAPI:
    app = FastAPI(title="SynapFlow 中文控制台 · Phase 3", version="0.3.0")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return WEBUI_HTML

    @app.get("/api/state")
    def get_state() -> dict[str, Any]:
        return runtime.get_state_summary()

    @app.post("/api/mode")
    def set_mode(req: ModeRequest) -> dict[str, Any]:
        try:
            return runtime.set_mode(req.mode)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/chat/stream")
    def chat_stream(req: ChatRequest) -> StreamingResponse:
        return StreamingResponse(
            runtime.stream_chat(
                message=req.message,
                session_id=req.session_id,
                mode=req.mode,
                max_new_tokens=req.max_new_tokens,
            ),
            media_type="text/event-stream",
        )

    @app.post("/api/chat/stop")
    def chat_stop() -> dict[str, Any]:
        return runtime.stop_generation()

    @app.post("/api/chat/clear")
    def chat_clear(req: ClearRequest) -> dict[str, Any]:
        return runtime.clear_chat(req.session_id)

    @app.post("/api/chat/new")
    def chat_new() -> dict[str, Any]:
        return runtime.new_session()

    @app.post("/api/closed_book")
    def closed_book(req: ClosedBookRequest) -> dict[str, Any]:
        try:
            return runtime.closed_book_retest(
                question=req.question,
                mode=req.mode,
                expected=req.expected,
                scope=req.scope,
                fact_key=req.fact_key,
            )
        except BusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/facts/learn")
    def learn_fact(req: LearnRequest) -> dict[str, Any]:
        try:
            return runtime.learn_fact(
                scope=req.scope.strip(),
                fact_key=req.fact_key.strip(),
                new_value=req.new_value.strip(),
                op=req.op,
                old_value=req.old_value.strip() if req.old_value else None,
                event_id=req.event_id,
                strategy=req.strategy,
                use_dev_gate=req.use_dev_gate,
            )
        except BusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/facts")
    def list_facts() -> dict[str, Any]:
        events = runtime.ledger.list_events(limit=200)
        active = list(runtime.ledger.get_active_facts().values())
        cb_map: dict[tuple[str, str], dict[str, Any]] = {}
        for r in runtime.closed_book_results:
            if r.get("scope") and r.get("fact_key"):
                cb_map[(r["scope"], r["fact_key"])] = r
        return {
            "events": events,
            "active_facts": [
                {
                    **f,
                    "closed_book_latest": cb_map.get((f["scope"], f["fact_key"])),
                }
                for f in active
            ],
            "stats": runtime.ledger.stats(),
        }

    @app.get("/api/metrics/curves")
    def metrics_curves() -> dict[str, Any]:
        return runtime.get_curves_payload()

    @app.get("/api/versions")
    def list_versions() -> dict[str, Any]:
        return {
            "active_version": runtime.active_version,
            "versions": runtime.ledger.list_versions(),
        }

    @app.post("/api/versions/rollback")
    def rollback(req: RollbackRequest) -> dict[str, Any]:
        try:
            return runtime.rollback_version(req.version_id)
        except BusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except CheckpointValidationError as exc:
            raise HTTPException(status_code=400, detail=f"回滚校验失败（保留原版本）: {exc}")

    @app.get("/api/status/hardware")
    def hw_status() -> dict[str, Any]:
        return runtime.get_hardware_status()

    @app.get("/api/status/sleep")
    def sleep_status() -> dict[str, Any]:
        return runtime.get_sleep_status()

    @app.get("/api/status/growth")
    def growth_status() -> dict[str, Any]:
        return runtime.get_growth_status()

    return app


WEBUI_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>SynapFlow 持续学习控制台 · Phase 3</title>
<style>
  :root {
    --bg: #0f172a;
    --panel: #1e293b;
    --panel2: #162032;
    --border: #334155;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --accent2: #22c55e;
    --warn: #f59e0b;
    --danger: #ef4444;
    --chip: #0f172a;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: "Noto Sans CJK SC", "Noto Sans SC", "PingFang SC", "Microsoft YaHei", "Inter", system-ui, sans-serif;
    background: var(--bg); color: var(--text); font-size: 14px; line-height: 1.5;
  }
  header {
    background: linear-gradient(90deg, #0f172a 0%, #172554 100%);
    border-bottom: 1px solid var(--border); padding: 14px 24px;
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 12px;
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .logo {
    width: 34px; height: 34px; border-radius: 10px;
    background: linear-gradient(135deg, #38bdf8, #6366f1);
    display: flex; align-items: center; justify-content: center; font-weight: 800; color: #fff;
  }
  .brand h1 { margin: 0; font-size: 18px; letter-spacing: 0.3px; }
  .brand .sub { font-size: 12px; color: var(--muted); }
  .status-strip { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .badge {
    background: rgba(15, 23, 42, 0.75); border: 1px solid var(--border);
    border-radius: 999px; padding: 4px 11px; font-size: 12px; color: var(--text);
  }
  .badge.ok { border-color: #16a34a; color: #86efac; }
  .badge.blue { border-color: #0284c7; color: #7dd3fc; }
  .badge.warn { border-color: #d97706; color: #fde68a; }
  nav.tabs {
    display: flex; gap: 6px; padding: 10px 24px; background: var(--panel2);
    border-bottom: 1px solid var(--border); overflow-x: auto;
  }
  nav.tabs button {
    background: transparent; border: 1px solid transparent; color: var(--muted);
    padding: 8px 16px; border-radius: 8px; cursor: pointer; font-size: 14px; font-weight: 500;
    transition: all 0.15s;
  }
  nav.tabs button:hover { color: var(--text); background: rgba(255,255,255,0.04); }
  nav.tabs button.active {
    background: rgba(56, 189, 248, 0.15); border-color: var(--accent); color: #e0f2fe;
  }
  main { max-width: 1380px; margin: 0 auto; padding: 18px 24px 40px; }
  .tab-panel { display: none; }
  .tab-panel.active { display: block; }
  .grid-2 { display: grid; grid-template-columns: 1.55fr 1fr; gap: 16px; }
  .grid-equal { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  .grid-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }
  .card {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 12px; padding: 16px; margin-bottom: 16px;
  }
  .card h2 { margin: 0 0 12px; font-size: 15px; display: flex; align-items: center; justify-content: space-between; }
  .card h3 { margin: 12px 0 8px; font-size: 13px; color: var(--muted); }
  .kpi { background: var(--panel2); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }
  .kpi .lbl { font-size: 12px; color: var(--muted); }
  .kpi .val { font-size: 22px; font-weight: 700; margin-top: 4px; color: #f8fafc; }
  .kpi .sub { font-size: 11px; color: var(--muted); margin-top: 2px; }
  .btn {
    background: #0284c7; color: #fff; border: none; border-radius: 8px;
    padding: 8px 14px; cursor: pointer; font-size: 13px; font-weight: 500;
  }
  .btn:hover { background: #0369a1; }
  .btn:disabled { opacity: 0.5; cursor: not-allowed; }
  .btn.sec { background: #334155; color: #e2e8f0; }
  .btn.sec:hover { background: #475569; }
  .btn.green { background: #16a34a; }
  .btn.green:hover { background: #15803d; }
  .btn.danger { background: #dc2626; }
  .btn.danger:hover { background: #b91c1c; }
  .btn-group { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
  .mode-btn {
    background: var(--panel2); border: 1px solid var(--border); color: var(--muted);
    padding: 6px 12px; border-radius: 8px; cursor: pointer; font-size: 13px;
  }
  .mode-btn.active { border-color: var(--accent); background: rgba(56,189,248,0.18); color: #fff; font-weight: 600; }
  .chat-box {
    background: var(--panel2); border: 1px solid var(--border); border-radius: 10px;
    height: 410px; overflow-y: auto; padding: 14px; display: flex; flex-direction: column; gap: 10px;
  }
  .msg { max-width: 85%; padding: 10px 14px; border-radius: 12px; white-space: pre-wrap; word-break: break-word; }
  .msg.user { align-self: flex-end; background: #0369a1; color: #fff; }
  .msg.assistant { align-self: flex-start; background: #263449; color: var(--text); border: 1px solid var(--border); }
  .msg .meta { font-size: 11px; color: #cbd5e1; opacity: 0.8; margin-bottom: 4px; }
  input, select, textarea {
    width: 100%; background: var(--panel2); border: 1px solid var(--border); color: var(--text);
    border-radius: 8px; padding: 8px 10px; font-size: 13px; font-family: inherit;
  }
  label { display: block; font-size: 12px; color: var(--muted); margin-bottom: 4px; margin-top: 10px; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 600; background: var(--panel2); }
  .tag { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }
  .tag.accepted, .tag.ok, .tag.committed { background: rgba(34,197,94,0.18); color: #86efac; }
  .tag.rejected, .tag.failed { background: rgba(239,68,68,0.18); color: #fca5a5; }
  .tag.training, .tag.pending { background: rgba(245,158,11,0.18); color: #fde68a; }
  .tag.reserved { background: rgba(148,163,184,0.18); color: #cbd5e1; }
  .note {
    background: rgba(56,189,248,0.08); border-left: 3px solid var(--accent);
    padding: 8px 12px; border-radius: 6px; font-size: 12.5px; color: #cbd5e1; margin-bottom: 12px;
  }
  .warn-note {
    background: rgba(245,158,11,0.08); border-left: 3px solid var(--warn);
    padding: 8px 12px; border-radius: 6px; font-size: 12.5px; color: #fde68a; margin-bottom: 12px;
  }
  .bar-bg { background: #0f172a; border-radius: 999px; height: 10px; overflow: hidden; margin-top: 4px; }
  .bar-fill { height: 100%; background: linear-gradient(90deg, #38bdf8, #6366f1); border-radius: 999px; }
  .svg-box { background: var(--panel2); border: 1px solid var(--border); border-radius: 10px; padding: 10px; }
  .toast {
    position: fixed; right: 20px; bottom: 20px; background: #1e293b; border: 1px solid var(--accent);
    color: #fff; padding: 10px 16px; border-radius: 10px; box-shadow: 0 8px 24px rgba(0,0,0,0.4);
    display: none; z-index: 999; max-width: 420px;
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <div class="logo">SF</div>
    <div>
      <h1>SynapFlow 持续学习控制台</h1>
      <div class="sub">Phase 3 演示环境 · 独立目录与账本 · 严格闭卷隔离</div>
    </div>
  </div>
  <div class="status-strip">
    <span class="badge blue" id="badge-model">模型：加载中</span>
    <span class="badge ok" id="badge-version">版本：v0</span>
    <span class="badge" id="badge-mode">模式：C（快速权重 F）</span>
    <span class="badge" id="badge-rag">检索：关闭</span>
    <span class="badge" id="badge-hist">历史轮次：0</span>
    <span class="badge warn" id="badge-task">状态：就绪</span>
  </div>
</header>

<nav class="tabs">
  <button class="active" data-tab="chat">1. 实时对话与闭卷验证</button>
  <button data-tab="memory">2. 记忆写入、管理与纠错</button>
  <button data-tab="curves">3. 权重变化与学习曲线</button>
  <button data-tab="hardware">4. 双 GPU 与未来阶段状态</button>
  <button data-tab="versions">5. 版本管理与回滚</button>
</nav>

<main>
  <!-- Tab 1: Chat & Closed-Book -->
  <section id="tab-chat" class="tab-panel active">
    <div class="grid-2">
      <div class="card">
        <h2>
          <span>实时对话（普通聊天默认不写权重）</span>
          <div class="btn-group">
            <button class="mode-btn" data-mode="A" id="mode-A">A 冻结底座</button>
            <button class="mode-btn" data-mode="B" id="mode-B">B 稀疏索引 RAG</button>
            <button class="mode-btn active" data-mode="C" id="mode-C">C 快速权重 F</button>
          </div>
        </h2>
        <div class="chat-box" id="chat-box"></div>
        <div style="display:flex; gap:8px; margin-top:10px;">
          <input id="chat-input" placeholder="输入问题（例如：Without guessing, give aurora-web's test command.）" />
          <button class="btn" id="btn-send">发送</button>
          <button class="btn danger" id="btn-stop">停止</button>
        </div>
        <div class="btn-group" style="margin-top:10px;">
          <button class="btn sec" id="btn-clear">清空上下文（不删权重）</button>
          <button class="btn sec" id="btn-new">新建会话</button>
        </div>
      </div>

      <div class="card">
        <h2>一键闭卷重测（空会话 · 禁检索 · 禁缓存复用）</h2>
        <div class="note">
          闭卷重测在服务端强制创建空会话，<code>history=[]</code>、关闭外部检索、关闭 KV 缓存复用，仅将当前问题送入模型。
        </div>
        <label>测试问题（建议用未训练过的改写问法）</label>
        <textarea id="cb-question" rows="3" placeholder="Lookup request: what active test command belongs to aurora-web?">Lookup request: what active test command belongs to aurora-web?</textarea>
        <div class="grid-equal" style="gap:10px;">
          <div>
            <label>对比模式</label>
            <select id="cb-mode">
              <option value="C" selected>C（快速权重 F · 闭卷）</option>
              <option value="A">A（冻结底座 · 闭卷）</option>
            </select>
          </div>
          <div>
            <label>预期答案（可选，用于计分）</label>
            <input id="cb-expected" placeholder="如 pnpm test" />
          </div>
        </div>
        <div class="btn-group" style="margin-top:12px;">
          <button class="btn green" id="btn-cb-run">执行闭卷重测</button>
          <button class="btn sec" id="btn-cb-ab">同时对比 A 与 C</button>
        </div>
        <div id="cb-result" style="margin-top:14px;"></div>
      </div>
    </div>
  </section>

  <!-- Tab 2: Memory Write & Correction -->
  <section id="tab-memory" class="tab-panel">
    <div class="grid-2">
      <div class="card">
        <h2>确认写入或更正记忆（仅此处触发权重训练）</h2>
        <div class="warn-note">
          仅接受人工确认的结构化事实。普通聊天不会进入权重；清空对话历史不会删除已写入的权重记忆。
        </div>
        <div class="grid-equal" style="gap:10px;">
          <div>
            <label>项目标识（scope）</label>
            <input id="mem-scope" placeholder="例如 aurora-web" value="aurora-web" />
          </div>
          <div>
            <label>事实键（fact_key）</label>
            <select id="mem-key">
              <option value="test_command">test_command（测试命令）</option>
              <option value="build_tool">build_tool（构建工具）</option>
              <option value="linter">linter（代码检查器）</option>
              <option value="package_manager">package_manager（包管理器）</option>
              <option value="deploy_target">deploy_target（部署目标）</option>
            </select>
          </div>
        </div>
        <div class="grid-equal" style="gap:10px;">
          <div>
            <label>旧值（更正时填写，可选）</label>
            <input id="mem-old" placeholder="首次写入可留空" />
          </div>
          <div>
            <label>新值（new_value）</label>
            <input id="mem-new" placeholder="例如 pnpm test" value="pnpm test" />
          </div>
        </div>
        <div class="grid-equal" style="gap:10px;">
          <div>
            <label>更新策略</label>
            <select id="mem-strategy">
              <option value="template_plus_anchor" selected>模板改写 + 旧事实锚点（推荐）</option>
              <option value="template_rewrite">仅确定性模板改写（8 条）</option>
              <option value="repeat_raw">重复原句（4 步）</option>
              <option value="single_step">单句 1 步基线</option>
            </select>
          </div>
          <div>
            <label>操作类型</label>
            <select id="mem-op">
              <option value="set" selected>新增 / 自动识别更正</option>
              <option value="correct">显式更正</option>
            </select>
          </div>
        </div>
        <label style="display:flex; align-items:center; gap:8px; margin-top:12px;">
          <input type="checkbox" id="mem-gate" style="width:auto;" />
          启用开发集门控验证（未通过则自动回滚并标记 rejected）
        </label>
        <div class="btn-group" style="margin-top:14px;">
          <button class="btn green" id="btn-learn">确认提交并训练快速权重 F</button>
          <span id="learn-status" style="font-size:12.5px; color:var(--muted);"></span>
        </div>
        <div id="learn-detail" style="margin-top:12px;"></div>
      </div>

      <div class="card">
        <h2>有效记忆账本（区分：已登记 / 已写入 / 闭卷答对）</h2>
        <div class="note">
          此管理视图仅读取 SQLite WAL 账本，闭卷推理路径绝不访问本账本。
        </div>
        <div style="overflow-x:auto;">
          <table>
            <thead>
              <tr><th>项目</th><th>事实键</th><th>当前值</th><th>事件状态</th><th>闭卷重测</th></tr>
            </thead>
            <tbody id="facts-tbody"><tr><td colspan="5" style="color:var(--muted)">暂无记录</td></tr></tbody>
          </table>
        </div>
        <h3>最近事件日志</h3>
        <div style="overflow-x:auto; max-height:240px;">
          <table>
            <thead>
              <tr><th>序号</th><th>事件</th><th>项目 / 键</th><th>变更</th><th>状态</th><th>版本</th></tr>
            </thead>
            <tbody id="events-tbody"><tr><td colspan="6" style="color:var(--muted)">暂无事件</td></tr></tbody>
          </table>
        </div>
      </div>
    </div>
  </section>

  <!-- Tab 3: Weights & Learning Curves -->
  <section id="tab-curves" class="tab-panel">
    <div class="grid-3">
      <div class="kpi">
        <div class="lbl">F / S 分支开关与可训练参数</div>
        <div class="val" id="kpi-params">未测</div>
        <div class="sub" id="kpi-branch-state">F: 开 | S: 关（Phase 3）</div>
      </div>
      <div class="kpi">
        <div class="lbl">写入通过率（含拒收与失败）</div>
        <div class="val" id="kpi-pass">未测</div>
        <div class="sub" id="kpi-pass-sub">0 / 0</div>
      </div>
      <div class="kpi">
        <div class="lbl">闭卷重测准确率</div>
        <div class="val" id="kpi-cb">未测</div>
        <div class="sub" id="kpi-cb-sub">0 / 0</div>
      </div>
    </div>

    <div class="grid-equal" style="margin-top:16px;">
      <div class="card">
        <h2>36 层快速权重 F 更新范数（最近一次写入 ||ΔW_F||₂）</h2>
        <div class="svg-box" id="chart-layers">尚无写入观测值（未测）</div>
      </div>
      <div class="card">
        <h2>在线训练损失曲线（真实步数）</h2>
        <div class="svg-box" id="chart-loss">尚无训练损失观测值（未测）</div>
      </div>
    </div>

    <div class="card">
      <h2>更新前后同题回答并排对比（闭卷，空会话）</h2>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr><th>版本</th><th>项目 / 键</th><th>旧值 → 新值</th><th>更新前回答</th><th>更新后回答</th><th>状态</th></tr>
          </thead>
          <tbody id="cmp-tbody"><tr><td colspan="6" style="color:var(--muted)">尚无对比记录</td></tr></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- Tab 4: Dual GPU & Reserved Phase 4/5 -->
  <section id="tab-hardware" class="tab-panel">
    <div class="grid-equal" id="gpu-cards"></div>
    <div class="grid-equal" style="margin-top:16px;">
      <div class="card">
        <h2>异步“睡眠”巩固（Phase 4 预留接口） <span class="tag reserved">未启用</span></h2>
        <div class="note" id="sleep-note">正在读取预留状态...</div>
        <div class="grid-equal">
          <div class="kpi"><div class="lbl">回放进度</div><div class="val" style="font-size:18px;" id="sleep-prog">未启用</div></div>
          <div class="kpi"><div class="lbl">待巩固队列积压</div><div class="val" style="font-size:18px;" id="sleep-queue">0</div></div>
        </div>
        <div style="font-size:12px; color:var(--muted); margin-top:10px;">API：<code>GET /api/status/sleep</code> · 禁止用模拟数据充当实测。</div>
      </div>
      <div class="card">
        <h2>自主神经生长（Phase 5 预留接口） <span class="tag reserved">未启用</span></h2>
        <div class="note" id="growth-note">正在读取预留状态...</div>
        <div class="grid-equal">
          <div class="kpi"><div class="lbl">活跃新增分支</div><div class="val" style="font-size:18px;" id="growth-blocks">0</div></div>
          <div class="kpi"><div class="lbl">累计新增通道</div><div class="val" style="font-size:18px;" id="growth-ch">0</div></div>
        </div>
        <div style="font-size:12px; color:var(--muted); margin-top:10px;">API：<code>GET /api/status/growth</code> · 仅展示真实注册状态。</div>
      </div>
    </div>
    <div style="font-size:12px; color:var(--muted); margin-top:8px;" id="hw-ts">采样时间：-</div>
  </section>

  <!-- Tab 5: Versions & Rollback -->
  <section id="tab-versions" class="tab-panel">
    <div class="card">
      <h2>检查点版本时间线与安全回滚</h2>
      <div class="note">
        回滚采用两阶段事务校验，仅切换演示环境权重并自动清空当前对话缓存；若目标检查点损坏或缺失，系统拒载并保持原版本完好。
      </div>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr><th>版本 ID</th><th>父版本</th><th>关联事件</th><th>项目 / 键</th><th>状态</th><th>创建时间 (UTC)</th><th>操作</th></tr>
          </thead>
          <tbody id="versions-tbody"><tr><td colspan="7" style="color:var(--muted)">加载中...</td></tr></tbody>
        </table>
      </div>
    </div>
  </section>
</main>

<div class="toast" id="toast"></div>

<script>
const $ = (id) => document.getElementById(id);
let currentSessionId = "default";
let currentMode = "C";

function toast(msg, ok = true) {
  const el = $("toast");
  el.textContent = msg;
  el.style.borderColor = ok ? "#22c55e" : "#ef4444";
  el.style.display = "block";
  clearTimeout(window.__tt);
  window.__tt = setTimeout(() => { el.style.display = "none"; }, 4200);
}

// Tabs
document.querySelectorAll("nav.tabs button").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("nav.tabs button").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $("tab-" + btn.dataset.tab).classList.add("active");
    refreshAll();
  });
});

// Mode switch
document.querySelectorAll(".mode-btn").forEach((btn) => {
  btn.addEventListener("click", async () => {
    const m = btn.dataset.mode;
    const res = await fetch("/api/mode", { method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify({mode: m}) });
    if (res.ok) {
      currentMode = m;
      document.querySelectorAll(".mode-btn").forEach((b) => b.classList.toggle("active", b.dataset.mode === m));
      toast("已切换至模式 " + m);
      refreshState();
    }
  });
});

function addChatBubble(role, text, metaText = "") {
  const box = $("chat-box");
  const div = document.createElement("div");
  div.className = "msg " + role;
  if (metaText) {
    const m = document.createElement("div");
    m.className = "meta";
    m.textContent = metaText;
    div.appendChild(m);
  }
  const content = document.createElement("span");
  content.textContent = text;
  div.appendChild(content);
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
  return content;
}

$("btn-send").addEventListener("click", async () => {
  const inp = $("chat-input");
  const msg = inp.value.trim();
  if (!msg) return;
  inp.value = "";
  addChatBubble("user", msg, "用户 · " + currentMode);
  const target = addChatBubble("assistant", "", "生成中...");
  const metaEl = target.parentElement.querySelector(".meta");
  $("btn-send").disabled = true;
  try {
    const resp = await fetch("/api/chat/stream", {
      method: "POST",
      headers: {"Content-Type":"application/json"},
      body: JSON.stringify({message: msg, session_id: currentSessionId, mode: currentMode, max_new_tokens: 96})
    });
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const parts = buf.split("\n\n");
      buf = parts.pop();
      for (const p of parts) {
        if (!p.startsWith("data: ")) continue;
        const d = JSON.parse(p.slice(6));
        if (d.type === "meta") {
          metaEl.textContent = `模式 ${d.mode} · 版本 ${d.active_version} · 检索=${d.retrieval_used ? "开启("+d.retrieved_facts_count+"条)" : "关闭"} · 历史=${d.history_turns_used}`;
        } else if (d.type === "token") {
          target.textContent += d.text;
          $("chat-box").scrollTop = $("chat-box").scrollHeight;
        } else if (d.type === "done" && d.stopped) {
          target.textContent += " [已停止]";
        } else if (d.error) {
          target.textContent += " [错误: " + d.error + "]";
        }
      }
    }
  } finally {
    $("btn-send").disabled = false;
    refreshState();
  }
});

$("chat-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter") $("btn-send").click();
});

$("btn-stop").addEventListener("click", async () => {
  await fetch("/api/chat/stop", { method: "POST" });
  toast("已发送停止信号");
});

$("btn-clear").addEventListener("click", async () => {
  await fetch("/api/chat/clear", { method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify({session_id: currentSessionId}) });
  $("chat-box").innerHTML = "";
  toast("已清空对话上下文（权重记忆完好保留）");
  refreshState();
});

$("btn-new").addEventListener("click", async () => {
  const r = await (await fetch("/api/chat/new", { method: "POST" })).json();
  currentSessionId = r.session_id;
  $("chat-box").innerHTML = "";
  toast("已创建新会话：" + currentSessionId);
  refreshState();
});

async function runClosedBook(mode) {
  const q = $("cb-question").value.trim();
  const exp = $("cb-expected").value.trim() || null;
  if (!q) return;
  const resp = await fetch("/api/closed_book", {
    method: "POST",
    headers: {"Content-Type":"application/json"},
    body: JSON.stringify({question: q, mode, expected: exp})
  });
  const d = await resp.json();
  if (!resp.ok) { toast(d.detail || "闭卷重测失败", false); return null; }
  return d;
}

$("btn-cb-run").addEventListener("click", async () => {
  const mode = $("cb-mode").value;
  $("cb-result").innerHTML = `<div class="note">正在执行闭卷重测（模式 ${mode}）...</div>`;
  const d = await runClosedBook(mode);
  if (!d) return;
  const tag = d.correct === true ? `<span class="tag accepted">答对</span>` : (d.correct === false ? `<span class="tag rejected">未命中</span>` : `<span class="tag reserved">未设预期值</span>`);
  $("cb-result").innerHTML = `
    <div class="kpi">
      <div class="lbl">闭卷模式 ${d.mode} · 版本 ${d.active_version} · ${d.elapsed_ms} ms ${tag}</div>
      <div style="margin-top:8px; font-size:15px; font-weight:600;">${d.answer || "(空输出)"}</div>
      <div class="sub">history_used=${d.history_used} · retrieval_used=${d.retrieval_used} · kv_cache_reused=${d.kv_cache_reused}</div>
    </div>`;
  refreshCurves();
});

$("btn-cb-ab").addEventListener("click", async () => {
  $("cb-result").innerHTML = `<div class="note">正在先后闭卷对比 A（冻结底座）与 C（快速权重 F）...</div>`;
  const a = await runClosedBook("A");
  const c = await runClosedBook("C");
  if (!a || !c) return;
  $("cb-result").innerHTML = `
    <div class="grid-equal" style="gap:10px;">
      <div class="kpi"><div class="lbl">A 冻结底座（闭卷）</div><div style="margin-top:6px;font-weight:600;">${a.answer || "(空)"}</div><div class="sub">${a.elapsed_ms} ms</div></div>
      <div class="kpi"><div class="lbl">C 快速权重 F（${c.active_version} 闭卷）</div><div style="margin-top:6px;font-weight:600;color:#86efac;">${c.answer || "(空)"}</div><div class="sub">${c.elapsed_ms} ms</div></div>
    </div>`;
  refreshCurves();
});

$("btn-learn").addEventListener("click", async () => {
  const payload = {
    scope: $("mem-scope").value.trim(),
    fact_key: $("mem-key").value,
    old_value: $("mem-old").value.trim() || null,
    new_value: $("mem-new").value.trim(),
    op: $("mem-op").value,
    strategy: $("mem-strategy").value,
    use_dev_gate: $("mem-gate").checked
  };
  if (!payload.scope || !payload.new_value) { toast("项目标识和新值不能为空", false); return; }
  $("btn-learn").disabled = true;
  $("learn-status").textContent = "训练快速权重 F 中...";
  try {
    const resp = await fetch("/api/facts/learn", { method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify(payload) });
    const d = await resp.json();
    if (!resp.ok) { toast(d.detail || "写入失败", false); $("learn-status").textContent = "失败：" + (d.detail || ""); return; }
    const cls = d.accepted ? "accepted" : "rejected";
    $("learn-detail").innerHTML = `
      <div class="kpi">
        <div class="lbl">事件 ${d.event_id} · <span class="tag ${cls}">${d.status}</span> · 版本 ${d.version_id || "未发布"} · ${d.gpu_seconds}s</div>
        <div style="margin-top:8px;font-size:13px;">
          原因：${d.reason}<br/>
          更新前闭卷：<code>${d.before_answer}</code> → 更新后闭卷：<code>${d.after_answer}</code><br/>
          步数：${d.optimizer_steps} · 有效监督 token：${d.supervised_tokens} · Losses：${(d.losses||[]).join(", ")}
        </div>
      </div>`;
    $("learn-status").textContent = d.accepted ? "写入完成并生成版本 " + d.version_id : "已拒绝：" + d.reason;
    toast(d.accepted ? "写入成功：" + d.version_id : "更新被拒收：" + d.reason, d.accepted);
    refreshAll();
  } finally {
    $("btn-learn").disabled = false;
  }
});

async function refreshState() {
  const s = await (await fetch("/api/state")).json();
  currentMode = s.mode;
  $("badge-model").textContent = "模型：" + s.model_id.split("/").pop() + " (BF16)";
  $("badge-version").textContent = "版本：" + s.active_version;
  $("badge-mode").textContent = "模式：" + (s.mode === "A" ? "A（冻结底座）" : s.mode === "B" ? "B（RAG 索引）" : "C（快速权重 F）");
  $("badge-rag").textContent = "检索：" + (s.retrieval_enabled ? "开启" : "关闭");
  $("badge-hist").textContent = "历史轮次：" + s.default_history_len;
  $("badge-task").textContent = "状态：" + s.current_task;
  document.querySelectorAll(".mode-btn").forEach((b) => b.classList.toggle("active", b.dataset.mode === s.mode));
}

async function refreshFacts() {
  const d = await (await fetch("/api/facts")).json();
  const ft = $("facts-tbody");
  if (!d.active_facts.length) {
    ft.innerHTML = `<tr><td colspan="5" style="color:var(--muted)">暂无有效记忆</td></tr>`;
  } else {
    ft.innerHTML = d.active_facts.map((f) => {
      const cb = f.closed_book_latest;
      const cbTxt = cb ? `<span class="tag ${cb.correct ? "accepted" : "rejected"}">${cb.correct ? "答对" : "未命中"}: ${cb.answer}</span>` : `<span class="tag reserved">未测</span>`;
      return `<tr><td><b>${f.scope}</b></td><td>${f.fact_key}</td><td><code>${f.value}</code></td><td><span class="tag accepted">已写入</span></td><td>${cbTxt}</td></tr>`;
    }).join("");
  }
  const et = $("events-tbody");
  if (!d.events.length) {
    et.innerHTML = `<tr><td colspan="6" style="color:var(--muted)">暂无事件</td></tr>`;
  } else {
    et.innerHTML = d.events.slice(0, 30).map((e) => `
      <tr>
        <td>#${e.seq}</td>
        <td>${e.event_id}</td>
        <td>${e.scope} / ${e.fact_key}</td>
        <td>${e.old_value ? e.old_value + " → " : ""}${e.new_value || ""}</td>
        <td><span class="tag ${e.status}">${e.status}</span></td>
        <td>${e.version_id || "-"}</td>
      </tr>`).join("");
  }
}

function renderLayerBars(deltas) {
  if (!deltas || !deltas.length) return "尚无写入观测值（未测）";
  const maxV = Math.max(...deltas.map((x) => x.delta_l2), 1e-9);
  const w = 580, h = 180, pad = 24;
  const bw = (w - pad * 2) / deltas.length;
  const bars = deltas.map((d, i) => {
    const bh = (d.delta_l2 / maxV) * (h - pad * 2);
    const x = pad + i * bw + 1;
    const y = h - pad - bh;
    return `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(2, bw - 2).toFixed(1)}" height="${bh.toFixed(1)}" fill="#38bdf8"><title>L${d.layer}: ${d.delta_l2}</title></rect>`;
  }).join("");
  return `<svg viewBox="0 0 ${w} ${h}" width="100%" height="${h}">${bars}<text x="${pad}" y="${h-6}" fill="#94a3b8" font-size="11">Layer 0</text><text x="${w-pad-48}" y="${h-6}" fill="#94a3b8" font-size="11">Layer ${deltas.length-1}</text><text x="${pad}" y="14" fill="#cbd5e1" font-size="11">max ||ΔW_F||₂ = ${maxV.toFixed(4)}</text></svg>`;
}

function renderLossSvg(history) {
  const pts = [];
  history.forEach((rec) => (rec.losses || []).forEach((lv) => pts.push(lv)));
  if (!pts.length) return "尚无训练损失观测值（未测）";
  const w = 580, h = 180, pad = 28;
  const maxV = Math.max(...pts), minV = Math.min(...pts);
  const span = Math.max(maxV - minV, 1e-6);
  const poly = pts.map((v, i) => {
    const x = pts.length === 1 ? w / 2 : pad + (i / (pts.length - 1)) * (w - pad * 2);
    const y = h - pad - ((v - minV) / span) * (h - pad * 2);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(" ");
  return `<svg viewBox="0 0 ${w} ${h}" width="100%" height="${h}"><polyline fill="none" stroke="#22c55e" stroke-width="2.5" points="${poly}"/><text x="${pad}" y="14" fill="#cbd5e1" font-size="11">max=${maxV.toFixed(3)}</text><text x="${pad}" y="${h-6}" fill="#94a3b8" font-size="11">min=${minV.toFixed(3)} · ${pts.length} 步</text></svg>`;
}

async function refreshCurves() {
  const c = await (await fetch("/api/metrics/curves")).json();
  $("kpi-params").textContent = (c.params_F / 1e6).toFixed(2) + "M / " + (c.params_S / 1e6).toFixed(2) + "M";
  $("kpi-branch-state").textContent = `F: ${c.branch_F_enabled ? "开" : "关"} | S: ${c.branch_S_enabled ? "开" : "关"}（Phase 3 冻结）`;
  $("kpi-pass").textContent = c.write_pass_rate.ratio === null ? "未测" : (c.write_pass_rate.ratio * 100).toFixed(1) + "%";
  $("kpi-pass-sub").textContent = `${c.write_pass_rate.passed} / ${c.write_pass_rate.total}`;
  $("kpi-cb").textContent = c.closed_book_accuracy.ratio === null ? "未测" : (c.closed_book_accuracy.ratio * 100).toFixed(1) + "%";
  $("kpi-cb-sub").textContent = `${c.closed_book_accuracy.correct} / ${c.closed_book_accuracy.total}`;
  $("chart-layers").innerHTML = renderLayerBars(c.layer_deltas);
  $("chart-loss").innerHTML = renderLossSvg(c.loss_history);

  const ct = $("cmp-tbody");
  if (!c.comparisons.length) {
    ct.innerHTML = `<tr><td colspan="6" style="color:var(--muted)">尚无对比记录</td></tr>`;
  } else {
    ct.innerHTML = [...c.comparisons].reverse().map((x) => `
      <tr>
        <td>${x.version_id || "-"}</td>
        <td><b>${x.scope}</b> / ${x.fact_key}</td>
        <td>${x.old_value ? x.old_value + " → " : ""}${x.new_value}</td>
        <td><code>${x.before_answer}</code></td>
        <td><code>${x.after_answer}</code></td>
        <td><span class="tag ${x.status}">${x.status}</span></td>
      </tr>`).join("");
  }
}

async function refreshHardware() {
  const [hw, sl, gr] = await Promise.all([
    fetch("/api/status/hardware").then((r) => r.json()),
    fetch("/api/status/sleep").then((r) => r.json()),
    fetch("/api/status/growth").then((r) => r.json()),
  ]);
  $("gpu-cards").innerHTML = hw.gpus.map((g) => {
    const pct = Math.round((g.memory_used_mib / g.memory_total_mib) * 100);
    return `
      <div class="card" style="margin-bottom:0;">
        <h2><span>GPU ${g.index} · ${g.name}</span><span class="tag ok">${g.utilization_gpu_pct}% 利用率</span></h2>
        <div style="font-size:12.5px; color:var(--muted); margin-bottom:8px;">${g.role}</div>
        <div style="display:flex; justify-content:space-between; font-size:12.5px;">
          <span>显存：${g.memory_used_mib} / ${g.memory_total_mib} MiB（余 ${g.memory_free_mib} MiB）</span>
          <span>${pct}%</span>
        </div>
        <div class="bar-bg"><div class="bar-fill" style="width:${pct}%"></div></div>
        <div style="margin-top:10px; font-size:12.5px;">当前任务：<b>${g.task}</b> · PCIe Gen${g.pcie_gen_current} x${g.pcie_width_current}</div>
      </div>`;
  }).join("");
  $("sleep-note").textContent = sl.note;
  $("sleep-prog").textContent = sl.replay_progress === null ? "未启用" : sl.replay_progress;
  $("sleep-queue").textContent = sl.queue_depth;
  $("growth-note").textContent = gr.note;
  $("growth-blocks").textContent = gr.active_blocks;
  $("growth-ch").textContent = gr.total_added_channels;
  $("hw-ts").textContent = "采样时间 (UTC)：" + hw.sampled_utc;
}

async function doRollback(vid) {
  if (!confirm(`确认将演示环境回滚至版本 ${vid}？当前对话缓存将被清空，历史版本仍保留。`)) return;
  const resp = await fetch("/api/versions/rollback", { method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify({version_id: vid}) });
  const d = await resp.json();
  if (!resp.ok) { toast(d.detail || "回滚失败", false); return; }
  toast(d.message);
  refreshAll();
}

async function refreshVersions() {
  const d = await (await fetch("/api/versions")).json();
  const vt = $("versions-tbody");
  vt.innerHTML = d.versions.map((v) => {
    const isAct = v.version_id === d.active_version;
    return `
      <tr>
        <td><b>${v.version_id}</b> ${isAct ? '<span class="tag accepted">当前</span>' : ""}</td>
        <td>${v.parent_version || "-"}</td>
        <td>${v.event_id || "-"}</td>
        <td>${v.scope ? v.scope + " / " + v.fact_key : "初始底座"}</td>
        <td><span class="tag ${v.status}">${v.status}</span></td>
        <td>${v.created_utc}</td>
        <td>${isAct ? "-" : `<button class="btn sec" onclick="doRollback('${v.version_id}')">回滚至此</button>`}</td>
      </tr>`;
  }).join("");
}

function refreshAll() {
  refreshState();
  refreshFacts();
  refreshCurves();
  refreshHardware();
  refreshVersions();
}

refreshAll();
setInterval(() => { refreshHardware(); refreshState(); }, 4000);
</script>
</body>
</html>
"""
