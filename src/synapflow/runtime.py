"""Isolated single-user demo runtime powering the Phase 3 Chinese WebUI.

Uses the exact same learning, dual-adapter, checkpoint, and ledger modules as the formal
benchmark suite, while keeping ALL weights, SQLite WAL ledger, and checkpoints strictly inside
an isolated demo directory (default: /data/synapflow/runs/webui_demo/).
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterator

import torch
from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

from synapflow.checkpoint import CheckpointValidationError, load_dual_checkpoint, save_dual_checkpoint
from synapflow.dataset_p3 import CATEGORIES, DEV_TEMPLATES, TRAIN_TEMPLATES
from synapflow.dual_adapter import (
    attach_dual_branches,
    get_branch_params,
    set_dual_state,
    set_trainable_branch,
)
from synapflow.env import query_nvidia_smi_gpus, set_deterministic_seed, utc_now_iso
from synapflow.eval_p3 import format_rag_prompt, generate_closed_book_answer, match_fact_answer
from synapflow.ledger import FactLedger, LedgerConflictError
from synapflow.model_utils import (
    build_optimizer,
    enable_training_checkpointing,
    load_frozen_qwen,
    load_tokenizer,
)
from synapflow.online_learner import OnlineFastWeightLearner


class _CancelStoppingCriteria(StoppingCriteria):
    def __init__(self, cancel_event: threading.Event) -> None:
        super().__init__()
        self.cancel_event = cancel_event

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
        return self.cancel_event.is_set()


class BusyError(RuntimeError):
    """Raised when a concurrent write/rollback/inference is rejected to prevent double training."""


class SynapFlowDemoRuntime:
    """Thread-safe single-user runtime wrapping Qwen3-4B BF16 + Dual F/S + SQLite WAL ledger."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-4B",
        model_revision: str = "1cfa9a7208912126459214e8b04321603b3df60c",
        placement_name: str = "o_proj_r128",
        target_modules: list[str] | None = None,
        rank: int = 128,
        alpha: float = 128.0,
        demo_dir: str | Path = "/data/synapflow/runs/webui_demo",
        device_index: int = 0,
        lr: float = 1.5e-4,
        seed: int = 42,
    ) -> None:
        self.model_id = model_id
        self.model_revision = model_revision
        self.placement_name = placement_name
        self.target_modules = target_modules or ["o_proj"]
        self.rank = rank
        self.alpha = alpha
        self.device_index = device_index
        self.lr = lr
        self.seed = seed

        self.demo_dir = Path(demo_dir)
        self.ckpt_root = self.demo_dir / "checkpoints"
        self.ckpt_root.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.demo_dir / "demo_metrics.jsonl"
        self.ledger = FactLedger(self.demo_dir / "demo_ledger.sqlite")

        # Strict serialization for GPU weight/inference mutations
        self._gpu_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._cancel_event = threading.Event()
        self.current_task = "初始化加载模型"
        self.mode = "C"  # A: frozen base, B: RAG index, C: fast weight F
        self.active_version = "v0"
        self.sessions: dict[str, list[dict[str, str]]] = {}
        self.default_session_id = "default"
        self.sessions[self.default_session_id] = []
        self.last_layer_deltas: list[dict[str, Any]] = []
        self.comparisons: list[dict[str, Any]] = []
        self.loss_history: list[dict[str, Any]] = []
        self.closed_book_results: list[dict[str, Any]] = []
        self.version_counter = 0

        self._load_metrics_history()
        self._init_model()

    def _load_metrics_history(self) -> None:
        if not self.metrics_path.exists():
            return
        for line in self.metrics_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            rtype = rec.get("type")
            if rtype == "loss":
                self.loss_history.append(rec)
            elif rtype == "comparison":
                self.comparisons.append(rec)
            elif rtype == "closed_book":
                self.closed_book_results.append(rec)
            elif rtype == "layer_deltas":
                self.last_layer_deltas = rec.get("deltas", [])

    def _append_metric(self, rec: dict[str, Any]) -> None:
        self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with self.metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _init_model(self) -> None:
        set_deterministic_seed(self.seed)
        self.device = torch.device(f"cuda:{self.device_index}")
        torch.cuda.set_device(self.device)
        self.tokenizer = load_tokenizer(self.model_id, self.model_revision)
        self.model = load_frozen_qwen(
            model_id=self.model_id,
            precision="bf16",
            device_index=self.device_index,
            revision=self.model_revision,
            attn_implementation="sdpa",
        )
        self.branch_meta = attach_dual_branches(
            model=self.model,
            placement_name=self.placement_name,
            target_modules=self.target_modules,
            rank=self.rank,
            alpha=self.alpha,
            seed_f=self.seed,
            seed_s=self.seed + 1000,
            dtype=torch.bfloat16,
        )
        enable_training_checkpointing(self.model)
        self.opt_F = build_optimizer(get_branch_params(self.model, "F"), "adamw", lr=self.lr)
        self.opt_S = build_optimizer(get_branch_params(self.model, "S"), "adamw", lr=self.lr)
        self.learner = OnlineFastWeightLearner(
            model=self.model,
            tokenizer=self.tokenizer,
            optimizer=self.opt_F,
            lr=self.lr,
            grad_clip=1.0,
            chunk_size=256,
            matched_steps=4,
            rewrite_k=8,
            anchor_k=4,
        )

        # Save clean v0 or restore active version on restart
        active_ver = self.ledger.get_active_version()
        existing_versions = self.ledger.list_versions()
        self.version_counter = max(
            [int(v["version_id"].removeprefix("v")) for v in existing_versions if v["version_id"].startswith("v") and v["version_id"][1:].isdigit()] or [0]
        )
        if active_ver and self.ledger.get_version(active_ver):
            vinfo = self.ledger.get_version(active_ver)
            load_dual_checkpoint(
                model=self.model,
                ckpt_dir=vinfo["ckpt_dir"],
                expected_model_id=self.model_id,
                expected_model_revision=self.model_revision,
                expected_placement_name=self.placement_name,
                opt_F=self.opt_F,
                opt_S=self.opt_S,
            )
            self.active_version = active_ver
        else:
            v0_dir = self.ckpt_root / "v0"
            save_dual_checkpoint(
                model=self.model,
                ckpt_dir=v0_dir,
                model_id=self.model_id,
                model_revision=self.model_revision,
                branch_meta=self.branch_meta,
                version_id="v0",
                parent_version=None,
                opt_F=self.opt_F,
                opt_S=self.opt_S,
            )
            self.ledger.register_version(
                version_id="v0",
                ckpt_dir=v0_dir,
                placement=self.placement_name,
                parent_version=None,
                status="committed",
                metrics={"note": "初始零输出底座检查点"},
            )
            self.ledger.set_active_version("v0")
            self.active_version = "v0"

        set_dual_state(self.model, True, False)
        set_trainable_branch(self.model, "none")
        self.model.eval()
        self.current_task = "空闲（就绪）"

    def _apply_mode_branches(self, mode: str) -> None:
        if mode == "A":
            set_dual_state(self.model, False, False)
        elif mode == "B":
            # Group B uses frozen base + point-in-time SQLite RAG index
            set_dual_state(self.model, False, False)
        elif mode == "C":
            set_dual_state(self.model, True, False)
        else:
            raise ValueError(f"Unsupported mode={mode!r}; expected A, B, or C")

    def get_state_summary(self) -> dict[str, Any]:
        ev_stats = self.ledger.stats()
        accepted = ev_stats.get("accepted", 0)
        attempted = ev_stats.get("accepted", 0) + ev_stats.get("rejected", 0) + ev_stats.get("failed", 0)
        cb_tested = len(self.closed_book_results)
        cb_correct = sum(1 for r in self.closed_book_results if r.get("correct") is True)
        return {
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "placement": self.placement_name,
            "mode": self.mode,
            "retrieval_enabled": self.mode == "B",
            "branch_F_enabled": self.mode == "C",
            "branch_S_enabled": False,
            "active_version": self.active_version,
            "params_F": self.branch_meta["params_F"],
            "params_S": self.branch_meta["params_S"],
            "trainable_now": self.branch_meta["params_F"] if self.mode == "C" else 0,
            "current_task": self.current_task,
            "event_stats": ev_stats,
            "write_pass_rate": {
                "passed": accepted,
                "total": attempted,
                "ratio": round(accepted / attempted, 4) if attempted else None,
            },
            "closed_book_accuracy": {
                "correct": cb_correct,
                "total": cb_tested,
                "ratio": round(cb_correct / cb_tested, 4) if cb_tested else None,
            },
            "categories": {k: v["label_zh"] for k, v in CATEGORIES.items()},
            "default_history_len": len(self.sessions.get(self.default_session_id, [])),
            "demo_dir": str(self.demo_dir),
            "timestamp_utc": utc_now_iso(),
        }

    def set_mode(self, mode: str) -> dict[str, Any]:
        if mode not in ("A", "B", "C"):
            raise ValueError("模式必须为 A、B 或 C")
        with self._gpu_lock:
            self.mode = mode
            self._apply_mode_branches(mode)
        return self.get_state_summary()

    def clear_chat(self, session_id: str | None = None) -> dict[str, Any]:
        sid = session_id or self.default_session_id
        self.sessions[sid] = []
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {"session_id": sid, "history_len": 0, "weights_preserved": True}

    def new_session(self) -> dict[str, Any]:
        sid = f"s_{uuid.uuid4().hex[:8]}"
        self.sessions[sid] = []
        self.default_session_id = sid
        return {"session_id": sid, "history_len": 0}

    def stop_generation(self) -> dict[str, Any]:
        self._cancel_event.set()
        return {"stop_requested": True}

    def stream_chat(
        self,
        message: str,
        session_id: str | None = None,
        mode: str | None = None,
        max_new_tokens: int = 128,
    ) -> Iterator[str]:
        """Stream SSE chunks from real Qwen3-4B. Normal chat NEVER modifies weights."""
        if not self._gpu_lock.acquire(blocking=False):
            yield f"data: {json.dumps({'error': '模型正忙，请稍候'}, ensure_ascii=False)}\n\n"
            return

        self._cancel_event.clear()
        sid = session_id or self.default_session_id
        use_mode = mode or self.mode
        self.current_task = f"流式对话（模式 {use_mode}）"
        history = self.sessions.setdefault(sid, [])
        retrieved_count = 0

        try:
            self._apply_mode_branches(use_mode)
            user_content = message
            if use_mode == "B":
                # Only Group B touches SQLite active facts index
                active = self.ledger.get_active_facts()
                q_low = message.lower()
                retrieved_count = sum(1 for (sc, _fk) in active if sc.lower() in q_low)
                user_content = format_rag_prompt(message, active)

            msgs = list(history) + [{"role": "user", "content": user_content}]
            rendered = self.tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            inputs = self.tokenizer(rendered, return_tensors="pt", add_special_tokens=False).to(self.device)
            streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
            stopping = StoppingCriteriaList([_CancelStoppingCriteria(self._cancel_event)])

            gen_kwargs = {
                **inputs,
                "max_new_tokens": int(max_new_tokens),
                "do_sample": False,
                "use_cache": True,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
                "streamer": streamer,
                "stopping_criteria": stopping,
            }
            self.model.eval()
            self.model.config.use_cache = True
            err_holder: list[str] = []

            def _gen() -> None:
                try:
                    with torch.no_grad():
                        self.model.generate(**gen_kwargs)
                except Exception as exc:
                    err_holder.append(f"{type(exc).__name__}: {exc}")

            t = threading.Thread(target=_gen, daemon=True)
            t.start()

            meta = {
                "type": "meta",
                "mode": use_mode,
                "session_id": sid,
                "active_version": self.active_version,
                "history_turns_used": len(history),
                "retrieval_used": use_mode == "B",
                "retrieved_facts_count": retrieved_count,
            }
            yield f"data: {json.dumps(meta, ensure_ascii=False)}\n\n"

            chunks: list[str] = []
            for tok_text in streamer:
                if tok_text:
                    chunks.append(tok_text)
                    yield f"data: {json.dumps({'type': 'token', 'text': tok_text}, ensure_ascii=False)}\n\n"
            t.join(timeout=30)

            full_reply = "".join(chunks).strip()
            history.append({"role": "user", "content": message})
            history.append({"role": "assistant", "content": full_reply})
            if err_holder:
                yield f"data: {json.dumps({'type': 'error', 'error': err_holder[0]}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'stopped': self._cancel_event.is_set(), 'reply': full_reply}, ensure_ascii=False)}\n\n"
        finally:
            self.current_task = "空闲（就绪）"
            self._gpu_lock.release()

    def closed_book_retest(
        self,
        question: str,
        mode: str = "C",
        expected: str | None = None,
        scope: str | None = None,
        fact_key: str | None = None,
        record_metric: bool = True,
    ) -> dict[str, Any]:
        """Server-enforced empty-session, zero-history, zero-retrieval, fresh-KV closed-book retest.

        Never reads self.ledger or self.sessions.
        """
        if mode not in ("A", "C"):
            raise ValueError("闭卷重测仅支持模式 A（冻结底座）或 C（快速权重 F）")
        if not self._gpu_lock.acquire(blocking=False):
            raise BusyError("模型正忙，无法同时执行闭卷重测")
        self.current_task = f"闭卷重测（模式 {mode}，空会话）"
        t0 = time.perf_counter()
        try:
            self._apply_mode_branches(mode)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            answer = generate_closed_book_answer(
                self.model, self.tokenizer, question, max_new_tokens=24
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            correct = match_fact_answer(answer, expected) if expected else None
            rec = {
                "type": "closed_book",
                "timestamp_utc": utc_now_iso(),
                "mode": mode,
                "active_version": self.active_version,
                "question": question,
                "answer": answer,
                "expected": expected,
                "correct": correct,
                "scope": scope,
                "fact_key": fact_key,
                "history_used": False,
                "retrieval_used": False,
                "kv_cache_reused": False,
                "elapsed_ms": elapsed_ms,
            }
            if record_metric and mode == "C" and expected:
                self.closed_book_results.append(rec)
                self._append_metric(rec)
            return rec
        finally:
            self.current_task = "空闲（就绪）"
            self._gpu_lock.release()

    def learn_fact(
        self,
        scope: str,
        fact_key: str,
        new_value: str,
        op: str = "set",
        old_value: str | None = None,
        event_id: str | None = None,
        strategy: str = "template_plus_anchor",
        use_dev_gate: bool = False,
    ) -> dict[str, Any]:
        """Explicitly confirmed online learning write onto branch F with versioned checkpointing."""
        if not self._write_lock.acquire(blocking=False):
            raise BusyError("正在执行记忆写入或版本切换，请勿重复提交")
        if not self._gpu_lock.acquire(blocking=False):
            self._write_lock.release()
            raise BusyError("GPU 正在服务推理或其它任务，请稍候重试")

        eid = event_id or f"ui_{uuid.uuid4().hex[:10]}"
        self.current_task = f"记忆写入中（{scope} · {fact_key}）"
        try:
            # 1. Check existing active value for supersession tracking
            active_facts = self.ledger.get_active_facts()
            existing = active_facts.get((scope, fact_key))
            supersedes = existing["active_event_id"] if existing else None
            eff_old = old_value if old_value else (existing["value"] if existing else None)
            eff_op = "correct" if (existing and op == "set") else op

            # 2. Record pending event atomically (does not yet commit current_facts until accepted)
            try:
                evt = self.ledger.record_event(
                    event_id=eid,
                    scope=scope,
                    fact_key=fact_key,
                    op=eff_op,
                    old_value=eff_old,
                    new_value=new_value,
                    supersedes=supersedes,
                    strategy=strategy,
                    status="training",
                    reason="开始在快速分支 F 上训练",
                    commit_fact=False,
                )
            except LedgerConflictError as exc:
                raise BusyError(str(exc)) from exc

            # 3. Capture before-update closed-book answer (strictly zero history / zero retrieval)
            probe_q = DEV_TEMPLATES[fact_key][0][0].format(scope=scope)
            self._apply_mode_branches("C")
            before_ans = generate_closed_book_answer(self.model, self.tokenizer, probe_q, max_new_tokens=24)

            # 4. Select training-side anchor facts (exclude current scope/key)
            anchors = [
                (v["scope"], v["fact_key"], v["value"])
                for (sc, fk), v in active_facts.items()
                if not (sc == scope and fk == fact_key) and v.get("value")
            ][:4]

            # 5. Train ONLY branch F
            res = self.learner.learn_fact(
                scope=scope,
                fact_key=fact_key,
                new_value=new_value,
                strategy=strategy,
                old_value=eff_old,
                anchor_facts=anchors,
                use_dev_gate=use_dev_gate,
                compute_layer_deltas=True,
            )

            # 6. Capture after-update closed-book answer
            self._apply_mode_branches("C")
            after_ans = generate_closed_book_answer(self.model, self.tokenizer, probe_q, max_new_tokens=24)

            new_ver_id = None
            if res["accepted"]:
                # Commit versioned checkpoint FIRST, then update SQLite ledger pointers
                self.version_counter += 1
                new_ver_id = f"v{self.version_counter}"
                ckpt_dir = self.ckpt_root / new_ver_id
                save_dual_checkpoint(
                    model=self.model,
                    ckpt_dir=ckpt_dir,
                    model_id=self.model_id,
                    model_revision=self.model_revision,
                    branch_meta=self.branch_meta,
                    version_id=new_ver_id,
                    parent_version=self.active_version,
                    opt_F=self.opt_F,
                    opt_S=self.opt_S,
                )
                self.ledger.register_version(
                    version_id=new_ver_id,
                    ckpt_dir=ckpt_dir,
                    placement=self.placement_name,
                    parent_version=self.active_version,
                    event_seq=evt["seq"],
                    event_id=eid,
                    scope=scope,
                    fact_key=fact_key,
                    status="committed",
                    metrics={
                        "strategy": strategy,
                        "losses": res["losses"],
                        "supervised_tokens": res["supervised_tokens"],
                        "gpu_seconds": res["gpu_seconds"],
                        "before_ans": before_ans,
                        "after_ans": after_ans,
                        "after_correct": match_fact_answer(after_ans, new_value),
                    },
                )
                # Commit current_facts entry cleanly
                with self.ledger._conn:
                    self.ledger._conn.execute(
                        """
                        INSERT INTO current_facts (scope, fact_key, active_event_id, value, retracted, version_seq, updated_utc)
                        VALUES (?, ?, ?, ?, 0, ?, ?)
                        ON CONFLICT(scope, fact_key) DO UPDATE SET
                            active_event_id = excluded.active_event_id,
                            value = excluded.value,
                            retracted = 0,
                            version_seq = excluded.version_seq,
                            updated_utc = excluded.updated_utc
                        """,
                        (scope, fact_key, eid, new_value, evt["seq"], utc_now_iso()),
                    )
                self.ledger.update_event_status(eid, status="accepted", reason=res["reason"], version_id=new_ver_id)
                self.ledger.set_active_version(new_ver_id)
                self.active_version = new_ver_id
                self.last_layer_deltas = res["layer_deltas"]
                self._append_metric({"type": "layer_deltas", "version_id": new_ver_id, "deltas": res["layer_deltas"], "timestamp_utc": utc_now_iso()})
                # Clear chat cache on version switch
                self.sessions[self.default_session_id] = []
            else:
                self.ledger.update_event_status(eid, status=res["status"], reason=res["reason"])

            loss_rec = {
                "type": "loss",
                "timestamp_utc": utc_now_iso(),
                "event_id": eid,
                "version_id": new_ver_id,
                "scope": scope,
                "fact_key": fact_key,
                "status": res["status"],
                "losses": res["losses"],
                "gpu_seconds": res["gpu_seconds"],
            }
            self.loss_history.append(loss_rec)
            self._append_metric(loss_rec)

            cmp_rec = {
                "type": "comparison",
                "timestamp_utc": utc_now_iso(),
                "event_id": eid,
                "version_id": new_ver_id,
                "scope": scope,
                "fact_key": fact_key,
                "question": probe_q,
                "old_value": eff_old,
                "new_value": new_value,
                "before_answer": before_ans,
                "after_answer": after_ans,
                "after_correct": match_fact_answer(after_ans, new_value),
                "status": res["status"],
            }
            self.comparisons.append(cmp_rec)
            self._append_metric(cmp_rec)

            return {
                "event_id": eid,
                "version_id": new_ver_id,
                "active_version": self.active_version,
                **res,
                "before_answer": before_ans,
                "after_answer": after_ans,
                "after_correct": match_fact_answer(after_ans, new_value),
            }
        finally:
            self.current_task = "空闲（就绪）"
            self._gpu_lock.release()
            self._write_lock.release()

    def rollback_version(self, target_version_id: str) -> dict[str, Any]:
        """Transactionally restore a previous demo checkpoint; old active version stays intact on failure."""
        if not self._write_lock.acquire(blocking=False):
            raise BusyError("正在执行写入或版本切换，请稍候")
        if not self._gpu_lock.acquire(blocking=False):
            self._write_lock.release()
            raise BusyError("GPU 正在服务其它任务，请稍候")

        self.current_task = f"回滚至版本 {target_version_id}"
        try:
            vinfo = self.ledger.get_version(target_version_id)
            if not vinfo:
                raise CheckpointValidationError(f"未找到版本 {target_version_id}")
            prev_ver = self.active_version
            load_dual_checkpoint(
                model=self.model,
                ckpt_dir=vinfo["ckpt_dir"],
                expected_model_id=self.model_id,
                expected_model_revision=self.model_revision,
                expected_placement_name=self.placement_name,
                opt_F=self.opt_F,
                opt_S=self.opt_S,
            )
            self.active_version = target_version_id
            self.ledger.set_active_version(target_version_id)
            # Clear chat sessions/KV cache on version switch
            self.sessions[self.default_session_id] = []
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return {
                "ok": True,
                "previous_version": prev_ver,
                "active_version": self.active_version,
                "message": f"已安全回滚至 {target_version_id} 并清空当前会话缓存",
            }
        finally:
            self.current_task = "空闲（就绪）"
            self._gpu_lock.release()
            self._write_lock.release()

    def get_hardware_status(self) -> dict[str, Any]:
        gpus = query_nvidia_smi_gpus()
        for g in gpus:
            if g.get("index") == 0:
                g["role"] = "主卡（BF16 在线推理 + F 写入）"
                g["task"] = self.current_task
            elif g.get("index") == 1:
                g["role"] = "副卡（预留 Phase 4 睡眠巩固）"
                g["task"] = "空闲（Phase 3 主卡模式）"
        return {"gpus": gpus, "sampled_utc": utc_now_iso()}

    def get_curves_payload(self) -> dict[str, Any]:
        state = self.get_state_summary()
        return {
            "write_pass_rate": state["write_pass_rate"],
            "closed_book_accuracy": state["closed_book_accuracy"],
            "params_F": self.branch_meta["params_F"],
            "params_S": self.branch_meta["params_S"],
            "branch_F_enabled": state["branch_F_enabled"],
            "branch_S_enabled": state["branch_S_enabled"],
            "layer_deltas": self.last_layer_deltas,
            "loss_history": self.loss_history[-30:],
            "comparisons": self.comparisons[-20:],
            "closed_book_results": self.closed_book_results[-30:],
        }

    def get_sleep_status(self) -> dict[str, Any]:
        return {
            "enabled": False,
            "phase": "Phase 4",
            "status": "未启用",
            "note": "将在 Phase 4 接入副卡 RTX 3080 Ti（INT8 @ 2048）异步慢速权重 S 巩固",
            "replay_progress": None,
            "queue_depth": 0,
            "events": [],
        }

    def get_growth_status(self) -> dict[str, Any]:
        return {
            "enabled": False,
            "phase": "Phase 5",
            "status": "未启用",
            "note": "将在 Phase 5 接入原型余弦门控与 64 通道非线性侧支按需生长",
            "active_blocks": 0,
            "total_added_channels": 0,
            "events": [],
        }
