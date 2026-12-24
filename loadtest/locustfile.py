"""Load test for the extra point of HW1 (run outside the image).

    pip install locust
    docker run --rm -p 8080:8080 --cpus=4 --memory=16g ghcr.io/<owner>/iris-oip:1.0.0
    locust -f loadtest/locustfile.py --host http://127.0.0.1:8080 \
        --headless -u 100 -r 20 -t 2m --csv loadtest/results/run

Report: RPS, p50/p95/p99 latency and error rate from loadtest/results/run_stats.csv.
"""

import json
import random
from pathlib import Path

from locust import HttpUser, between, task

EXAMPLE = json.loads((Path(__file__).resolve().parents[1] / "examples" / "request.json").read_text())
MODEL = "iris"


class InferenceUser(HttpUser):
    wait_time = between(0, 0.05)

    @task(10)
    def infer(self):
        body = json.loads(json.dumps(EXAMPLE))
        body["inputs"][0]["data"] = [round(random.uniform(-2, 2), 3) for _ in range(4)]
        self.client.post(f"/v2/models/{MODEL}/infer", json=body, name="infer")

    @task(1)
    def metadata(self):
        self.client.get(f"/v2/models/{MODEL}", name="metadata")
