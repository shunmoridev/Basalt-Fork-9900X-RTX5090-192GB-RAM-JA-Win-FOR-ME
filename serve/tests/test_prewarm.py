import json
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.prewarm import Prewarm
from serve.service import Service
from serve.util.text import ByteTokenizer


class WarmEngine(MockEngine):
    def __init__(self, tok):
        super().__init__(tok, "hi", max_context=4096)
        self.info = {"prompt_prewarm": 1}
        self.started = threading.Event()
        self.release = threading.Event()
        self.cancelled = threading.Event()

    def generate(self, ids, max_new, sampling, cancel, *, prewarm=False, **kwargs):
        if not prewarm:
            yield from super().generate(ids, max_new, sampling, cancel, **kwargs)
            return
        self.started.set()
        while not cancel.is_set() and not self.release.wait(0.01):
            pass
        if cancel.is_set():
            self.cancelled.set()
        self.last = {"prompt_tokens": len(ids), "finish": "cancel" if cancel.is_set() else "warmed"}


def test_prewarm_http():
    tok = ByteTokenizer()
    engine = WarmEngine(tok)
    template = Path(__file__).resolve().parents[1] / "chat_template.jinja"
    svc = Service(engine, tok, ChatTemplate.from_file(template))
    httpd = serve(svc, port=0)
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    path = "/v1/basalt/prewarm"
    alias = "/v1/strata/prewarm"
    messages = {"messages": [{"role": "user", "content": "Read the build output"}]}

    def post(route, body):
        req = urllib.request.Request(base + route, json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=4) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            return e.code, json.load(e)

    try:
        assert post(path, messages)[0] == 404
        svc.prewarm = Prewarm(svc)
        assert post(path, {"branches": []})[0] == 400
        assert post(path, {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]})[0] == 400
        status, job = post(path, {"branches": [messages, messages]})
        assert status == 202 and job["status"] == "queued"
        assert engine.started.wait(2)
        assert post(alias, messages)[1]["status"] == "skipped_busy"
        engine.release.set()

        def result(ticket):
            for _ in range(200):
                status, data = post(alias, {"job_id": ticket["job_id"]})
                if status == 200 and data["status"] != "queued":
                    return data
                time.sleep(0.01)
            raise AssertionError("prewarm job never finished")

        out = result(job)
        assert out["status"] == "warmed" and out["cached_tokens"] > 0
        assert len(out["branches"]) == 2
        for branch in out["branches"]:
            assert 0 <= branch["warm_latency_ms"] <= out["warm_latency_ms"]
        engine.release.clear()
        engine.started.clear()
        status, job = post(path, messages)
        assert status == 202 and engine.started.wait(2)
        assert post("/v1/chat/completions", {**messages, "model": "basalt", "max_tokens": 8})[0] == 200
        assert engine.cancelled.is_set()
        assert result(job)["status"] == "skipped_busy"
    finally:
        svc.stop()
        engine.release.set()
        httpd.shutdown()
        httpd.server_close()
