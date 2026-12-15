#!/usr/bin/env bash
set -e

NODE="otel-control-plane"
NS="otel-demo"
docker start "$NODE"
echo "Ожидаем доступности Kubernetes"
until kubectl --context kind-otel get nodes >/dev/null 2>&1; do
  sleep 2
done

kubectl config use-context kind-otel

kubectl wait --for=condition=Ready node/"$NODE" --timeout=120s

kubectl -n "$NS" port-forward svc/frontend-proxy 8080:8080 &
kubectl -n "$NS" port-forward svc/prometheus 9090:9090 &
kubectl -n "$NS" port-forward deployment/jaeger 16686:16686 &

trap 'kill $(jobs -pr) 2>/dev/null || true' EXIT

echo "OpenTelemetry Demo запущен!"
echo "Магазин:    http://localhost:8080"
echo "Grafana:    http://localhost:8080/grafana/"
echo "Flagd:      http://localhost:8080/feature"
echo "Jaeger:     http://localhost:16686/jaeger/ui/"
echo "Prometheus: http://localhost:9090"

wait
