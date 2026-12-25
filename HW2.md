# ДЗ2: сервис в Kubernetes

## Состав

| Файл | Ресурс |
|---|---|
| `k8s/configmap.yaml` | ConfigMap `inference-config`: `MODEL_NAME`, `MODEL_PATH`, адрес Redis |
| `k8s/pvc.yaml` | PVC `inference-data`, динамический, StorageClass по умолчанию |
| `k8s/job.yaml` | Job `model-download`: качает модель с HF на PVC и проверяет SHA256; если HF недоступен, копирует файл из образа |
| `k8s/deployment.yaml` | Deployment `inference`: 2 реплики, образ `1.1.0`, requests/limits, пробы, PVC с `readOnly` |
| `k8s/service.yaml` | Service `inference`, ClusterIP, порт 8080 |
| `k8s/hpa.yaml` | HPA `inference`: от 2 до 3 реплик, порог 50 % CPU |
| `k8s/secret.yaml` | Secret `inference-db`: пароль базы признаков (заглушка, скрипт курса подставляет временный) |
| `k8s/feature-db-deployment.yaml` | Deployment `feature-db`: тестовая база признаков Redis, пароль из Secret `inference-db` |
| `k8s/feature-db-service.yaml` | Service `feature-db`, ClusterIP, порт 6379 |
| `check.yaml` | транспорт, порт, пример запроса, параметры доп. заданий (схема восстановлена из скрипта курса) |
| `examples/request.json` | пример inference-запроса |
| `examples/db-request.json` | запрос с `feature_key`: если ключ есть в Redis, признаки берутся оттуда, иначе из `inputs` |

Образы:

- `1.1.0` — сервис из ДЗ1 плюс чтение признаков из Redis;
- `2.0.0` — тот же код, отличается только `"versions"` в метаданных. Нужен для проверки обновления и отката.

Модель на PVC ищется по пути из `MODEL_PATH`. Пока Job не положил файл, реплика жива (`/v2/health/live` = 200),
но не готова (`/v2/health/ready` = 503). Как только файл появляется, сервис загружает модель и переходит в Ready.

## Локальная проверка в kind (без публикации)

```bash
brew install kind kubectl
kind create cluster --name hw2
kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/latest/download/components.yaml
kubectl -n kube-system patch deploy metrics-server --type=json \
  -p '[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]'

# Образы собираются локально и загружаются прямо в kind
docker build -t ghcr.io/nikafortem/iris-oip:1.1.0 --build-arg MODEL_VERSION=1.1.0 .
docker build -t ghcr.io/nikafortem/iris-oip:2.0.0 --build-arg MODEL_VERSION=2.0.0 .
kind load docker-image ghcr.io/nikafortem/iris-oip:1.1.0 ghcr.io/nikafortem/iris-oip:2.0.0 --name hw2

# Namespace с той же политикой безопасности, что у скрипта курса
kubectl create ns hw2-local
kubectl label ns hw2-local pod-security.kubernetes.io/enforce=baseline
kubectl -n hw2-local apply -f k8s/
kubectl -n hw2-local wait --for=condition=complete job/model-download --timeout=180s
kubectl -n hw2-local rollout status deploy/inference --timeout=180s
kubectl -n hw2-local get pods,svc,pvc,hpa
```

### Самопроверка по критериям

```bash
NS=hw2-local

# 1. Две готовые реплики, образ закреплён, ресурсы заданы
kubectl -n $NS get deploy inference -o wide

# 2. DNS из отдельного пода
kubectl -n $NS run curl --rm -i --restart=Never --image=curlimages/curl -- \
  curl -s http://inference.$NS.svc.cluster.local:8080/v2/models/iris

#    port-forward: метаданные и inference
kubectl -n $NS port-forward svc/inference 8080:8080 &
curl -s localhost:8080/v2/models/iris; echo
curl -s -H 'content-type: application/json' -d @examples/request.json localhost:8080/v2/models/iris/infer; echo

# 3. Смена MODEL_NAME через ConfigMap
kubectl -n $NS patch configmap inference-config --type=merge -p '{"data":{"MODEL_NAME":"iris-renamed"}}'
kubectl -n $NS rollout restart deploy/inference && kubectl -n $NS rollout status deploy/inference
kill %1; kubectl -n $NS port-forward svc/inference 8080:8080 &
curl -s localhost:8080/v2/models/iris-renamed; echo
kubectl -n $NS patch configmap inference-config --type=merge -p '{"data":{"MODEL_NAME":"iris"}}'
kubectl -n $NS rollout restart deploy/inference && kubectl -n $NS rollout status deploy/inference

# 4. Новая реплика берёт модель с того же PVC, Job не перезапускается
kubectl -n $NS delete pod -l app=inference
kubectl -n $NS rollout status deploy/inference
kubectl -n $NS logs -l app=inference --tail=5 | grep "model loaded"
kubectl -n $NS get job model-download        # COMPLETIONS 1/1, новых запусков нет

# 5. Пробы и восстановление
kubectl -n $NS describe deploy inference | grep -E "Liveness|Readiness"

# 6. (доп.) Обновление и откат
kubectl -n $NS set image deploy/inference inference=ghcr.io/nikafortem/iris-oip:2.0.0
kubectl -n $NS rollout status deploy/inference
kill %1; kubectl -n $NS port-forward svc/inference 8080:8080 &
curl -s localhost:8080/v2/models/iris; echo    # "versions":["2.0.0"]
kubectl -n $NS rollout undo deploy/inference && kubectl -n $NS rollout status deploy/inference
kill %1; kubectl -n $NS port-forward svc/inference 8080:8080 &
curl -s localhost:8080/v2/models/iris; echo    # "versions":["1.1.0"]

# 7. (доп.) HPA под нагрузкой: в одном терминале нагрузка, в другом наблюдение
kubectl -n $NS run load --rm -i --restart=Never --image=busybox -- /bin/sh -c \
  'while true; do wget -q -O- --header=content-type:application/json \
   --post-data="{\"inputs\":[{\"name\":\"input\",\"datatype\":\"FP32\",\"shape\":[1,4],\"data\":[1,0.5,1,1.7]}]}" \
   http://inference:8080/v2/models/iris/infer >/dev/null; done'
kubectl -n $NS get hpa inference -w            # REPLICAS 2 -> 3, после остановки нагрузки через ~1-2 мин снова 2
```

### База признаков (доп. 8) локально

Redis `feature-db` разворачивается вместе со всеми манифестами. Пароль он берёт из Secret `inference-db`,
сервис — оттуда же: из переменной `REDIS_PASSWORD` и из смонтированного файла `/etc/inference-db/password`.
Файл перечитывается при каждом подключении, поэтому смена пароля подхватывается без перезапуска.

```bash
NS=hw2-local
kubectl -n $NS rollout status deploy/feature-db
kubectl -n $NS port-forward svc/inference 8080:8080 &

# Ключа нет: ответ по inputs запроса (setosa)
kubectl -n $NS exec deploy/feature-db -c redis -- redis-cli DEL flower:1
curl -s -H 'content-type: application/json' -d @examples/db-request.json localhost:8080/v2/models/iris/infer; echo
# Признаки в базе: ответ по ним (virginica)
kubectl -n $NS exec deploy/feature-db -c redis -- redis-cli SET flower:1 '[1.0, 0.0, 1.0, 1.1]'
curl -s -H 'content-type: application/json' -d @examples/db-request.json localhost:8080/v2/models/iris/infer; echo
```

Уборка: `kubectl delete ns hw2-local`.

## Публикация образов для сдачи

После того как ДЗ1 принято и ветка `hw2` влита в `main`:

```bash
git tag v1.1.0 && git push origin v1.1.0
git tag v2.0.0 && git push origin v2.0.0
```
