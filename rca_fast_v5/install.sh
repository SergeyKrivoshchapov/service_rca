#!/usr/bin/env bash
# Explicit one-time installation in the local demo. Never upgrades an existing release.
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
cd "$root"
for tool in helm docker kubectl python;do command -v "$tool" >/dev/null || { echo "Не установлен $tool"; exit 1; };done
python -c 'import yaml'
python - <<'PY'
import sys
sys.path[:0]=['rca_6h','rca_6h/collector']
import runtime
with runtime.lock():
    print('Проверен локальный kind-otel, UID otel-demo',runtime.boot())
PY
if [[ -z "$(kubectl --context kind-otel get crd networkchaos.chaos-mesh.org --ignore-not-found -o name)" ]];then
  helm install chaos-mesh chaos-mesh --repo https://charts.chaos-mesh.org --kube-context kind-otel --namespace chaos-mesh --create-namespace \
    --set chaosDaemon.runtime=containerd --set chaosDaemon.socketPath=/run/containerd/containerd.sock \
    --set dashboard.create=false --set controllerManager.replicaCount=1 --wait --timeout 5m
fi
if ! docker exec otel-control-plane crictl images | grep -qE 'grafana/k6[[:space:]]+1\.3\.0'; then
  docker image inspect grafana/k6:1.3.0 >/dev/null 2>&1 || docker pull grafana/k6:1.3.0
  docker save grafana/k6:1.3.0 | docker exec -i otel-control-plane ctr -n k8s.io images import -
fi
cd "$root/.."
python "$root/run.py" check
