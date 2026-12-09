"""Idle-only text prefill through the model's existing conversation cache."""
from dataclasses import dataclass, field
import threading
import time
import uuid

from serve.frontend import forced_call, openai_to_messages


def prepare_branches(req, dialect):
    """Normalize candidates with the same template inputs as Chat Completions."""
    candidates = req.get("branches", [req])
    if not isinstance(candidates, list) or not 1 <= len(candidates) <= 4:
        raise ValueError("branches: one to four message objects")
    if "branches" in req and "messages" in req:
        raise ValueError("send messages or branches")
    shared = {k: v for k, v in req.items() if k != "branches"}
    result = []
    for branch in candidates:
        if not isinstance(branch, dict):
            raise ValueError("each branch must be a message object")
        candidate = {**shared, **branch}
        raw = candidate.get("messages")
        if isinstance(raw, list):
            for message in raw:
                content = message.get("content") if isinstance(message, dict) else None
                if isinstance(content, list) and any(not isinstance(part, dict) or part.get("type") != "text"
                                                    for part in content):
                    raise ValueError("prewarm accepts text content only")
        messages, tools, kw = openai_to_messages(candidate)
        tools, force = forced_call(candidate.get("tool_choice"), tools, dialect.forced_opening)
        result.append((messages, tools, kw, force))
    return result


@dataclass
class WarmJob:
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    cancel: threading.Event = field(default_factory=threading.Event)
    status: str = "queued"
    cached_tokens: int = 0
    warm_latency_ms: float = 0.0
    branches: list = field(default_factory=list)

    def view(self):
        return {"job_id": self.id, "status": self.status, "cached_tokens": self.cached_tokens,
                "warm_latency_ms": self.warm_latency_ms, "branches": list(self.branches)}


class Prewarm:
    def __init__(self, service):
        self.svc = service
        self.lock = threading.Lock()
        self.jobs = {}
        self.active = None
        self.interactive = 0

    def reserve(self):
        with self.lock:
            self.interactive += 1
            if self.active is not None:
                self.active.cancel.set()

    def release(self):
        with self.lock:
            self.interactive -= 1

    def preempt(self):
        with self.lock:
            if self.active is not None:
                self.active.cancel.set()

    def status(self, job_id):
        with self.lock:
            job = self.jobs.get(job_id)
            return job.view() if job is not None else None

    def submit(self, branches):
        svc = self.svc
        with self.lock:
            with svc.status_lock:
                busy = svc.status["busy"] or svc.status["queued"]
            engine = svc.engine
            job = WarmJob()
            if (busy or self.interactive or self.active is not None or svc.stopping.is_set() or not svc.loaded()
                    or not engine.info.get("prompt_prewarm") or not svc.fifo.acquire(blocking=False)):
                job.status = "skipped_busy"
                return job.view()
            self.jobs[job.id] = job
            if len(self.jobs) > 16:
                del self.jobs[next(iter(self.jobs))]
            self.active = job
            try:
                threading.Thread(target=self._run, args=(job, branches), name="basalt-prewarm", daemon=True).start()
            except BaseException:
                self.active = None
                del self.jobs[job.id]
                svc.fifo.release()
                raise
            return job.view()

    def _run(self, job, branches):
        svc = self.svc
        start = time.monotonic()
        try:
            for messages, tools, kw, force in branches:
                if job.cancel.is_set():
                    break
                started = time.monotonic()
                cached = 0
                result = "skipped_busy"
                try:
                    prompt, _, _ = svc.prepare(messages, tools, kw, 1, force=force)
                    if not job.cancel.is_set():
                        before = getattr(svc.engine, "last", None)
                        for _ in svc.engine.generate(prompt, 1, {}, job.cancel, prewarm=True):
                            pass
                        last = svc.engine.last
                        if last is not before and last.get("finish") == "warmed":
                            cached = last["prompt_tokens"] - 1
                            result = "warmed"
                except Exception as e:
                    if not job.cancel.is_set():
                        print(f"[server] prewarm branch failed ({type(e).__name__})", flush=True)
                        result = "failed"
                with self.lock:
                    job.branches.append({"status": result, "cached_tokens": cached,
                                         "warm_latency_ms": (time.monotonic() - started) * 1000})
                    job.cached_tokens = max(job.cached_tokens, cached)
        finally:
            with self.lock:
                job.warm_latency_ms = (time.monotonic() - start) * 1000
                job.status = ("warmed" if job.cached_tokens else "skipped_busy" if job.cancel.is_set()
                              else "failed")
                self.active = None
                svc.fifo.release()
