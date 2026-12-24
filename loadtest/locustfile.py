"""Load profile for the inference service.

Each virtual user sends inference requests with random (valid) features
and, rarely, reads the model metadata. FastHttpUser is used so that the load
generator itself is not the bottleneck.

Run all scenarios and build the report:  loadtest/run.sh
Single manual run:
    locust -f loadtest/locustfile.py --host http://127.0.0.1:8080 \
        --headless -u 50 -r 50 -t 60s
"""

import json
import random
from pathlib import Path

from locust import FastHttpUser, between, task

EXAMPLE = json.loads((Path(__file__).resolve().parents[1] / "examples" / "request.json").read_text())
MODEL = "iris"


def random_request() -> dict:
    body = json.loads(json.dumps(EXAMPLE))
    body.pop("id", None)
    body["inputs"][0]["data"] = [round(random.uniform(-2.5, 2.5), 4) for _ in range(4)]
    return body


class InferenceUser(FastHttpUser):
    wait_time = between(0, 0.01)

    @task(20)
    def infer(self):
        with self.client.post(f"/v2/models/{MODEL}/infer", json=random_request(),
                              name="POST /infer", catch_response=True) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}")
            elif len(resp.json()["outputs"][0]["data"]) != 3:
                resp.failure("unexpected output shape")

    @task(1)
    def metadata(self):
        self.client.get(f"/v2/models/{MODEL}", name="GET /models/iris")
