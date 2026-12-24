#!/usr/bin/env bash
# Load test of the published image with the grader's resources (4 CPU, 16 GB RAM).
#
#   loadtest/run.sh                                   # image 1.0.0, 1 uvicorn worker
#   loadtest/run.sh ghcr.io/nikafortem/iris-oip:1.0.0 4   # same image, 4 workers
#
# For every number of concurrent users in USERS it runs locust for DURATION,
# samples `docker stats` of the container and saves everything to
# loadtest/results/workers-<N>/. Then run:  python loadtest/make_report.py
set -euo pipefail

IMAGE="${1:-ghcr.io/nikafortem/iris-oip:1.0.0}"
WORKERS="${2:-1}"
USERS="${USERS:-10 50 100 200}"
DURATION="${DURATION:-60s}"
LOCUST_PROCESSES="${LOCUST_PROCESSES:-4}"
PORT="${PORT:-8080}"
NAME="iris-load"
OUT="loadtest/results/workers-${WORKERS}"

cd "$(dirname "$0")/.."
command -v locust >/dev/null || { echo "locust not found: pip install locust"; exit 1; }
mkdir -p "$OUT"

cleanup() {
  [[ -n "${STATS_PID:-}" ]] && kill "$STATS_PID" 2>/dev/null || true
  docker rm -f "$NAME" >/dev/null 2>&1 || true
}
trap cleanup EXIT

docker rm -f "$NAME" >/dev/null 2>&1 || true
docker pull -q "$IMAGE" >/dev/null
docker run -d --name "$NAME" --cpus=4 --memory=16g -p "127.0.0.1:${PORT}:8080" "$IMAGE" \
  uvicorn app.main:app --host 0.0.0.0 --port 8080 --workers "$WORKERS" \
  --limit-concurrency 64 --no-access-log --log-level warning >/dev/null

echo "Waiting for the service to become ready..."
for _ in $(seq 1 60); do
  curl -fs "http://127.0.0.1:${PORT}/v2/health/ready" >/dev/null && break
  sleep 1
done
curl -fs "http://127.0.0.1:${PORT}/v2/health/ready" >/dev/null || { docker logs "$NAME"; exit 1; }

# Environment description for the report.
{
  echo "image=$IMAGE"
  echo "image_digest=$(docker image inspect "$IMAGE" --format '{{index .RepoDigests 0}}' 2>/dev/null || echo unknown)"
  echo "workers=$WORKERS"
  echo "container_limits=--cpus=4 --memory=16g"
  echo "duration=$DURATION"
  echo "locust_processes=$LOCUST_PROCESSES"
  echo "host=$(uname -sm)"
  echo "host_cpus=$(sysctl -n hw.ncpu 2>/dev/null || nproc)"
  echo "docker_vm_cpus=$(docker info --format '{{.NCPU}}')"
  echo "docker_vm_memory_bytes=$(docker info --format '{{.MemTotal}}')"
  echo "date=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$OUT/env.txt"

for U in $USERS; do
  echo "=== ${U} users, ${DURATION} ==="
  : > "$OUT/u${U}_docker.csv"
  ( while true; do
      docker stats --no-stream --format '{{.CPUPerc}},{{.MemUsage}}' "$NAME" >> "$OUT/u${U}_docker.csv" 2>/dev/null || true
    done ) &
  STATS_PID=$!
  locust -f loadtest/locustfile.py --host "http://127.0.0.1:${PORT}" --headless \
    -u "$U" -r "$U" -t "$DURATION" --processes "$LOCUST_PROCESSES" \
    --csv "$OUT/u${U}" --only-summary --exit-code-on-error 0 2>&1 | tail -n 25
  kill "$STATS_PID" 2>/dev/null || true
  wait "$STATS_PID" 2>/dev/null || true
  STATS_PID=""
  sleep 5   # let the service calm down between scenarios
done

echo "Service is still healthy after the test:"
curl -s "http://127.0.0.1:${PORT}/v2/health/ready"; echo
echo "Results: $OUT. Now run: python loadtest/make_report.py"
