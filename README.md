quick start

```bash
sudo pacman -Syu --needed docker kind kubectl helm
sudo systemctl enable --now docker
docker info
```

```bash
kind create cluster --name otel
helm repo add open-telemetry https://open-telemetry.github.io/opentelemetry-helm-charts
helm repo update
helm install otel-demo open-telemetry/opentelemetry-demo
  --namespace otel-demo --create-namespace --wait --timeout 10m
```

```bash
kubectl -n otel-demo port-forward svc/frontend-proxy 8080:8080
```

`http://localhost:8080`
Jaeger — `http://localhost:8080/jaeger/ui/`
Grafana — `http://localhost:8080/grafana/`.

```bash
docker stop otel-control-plane
```

run

```bash
docker start otel-control-plane
kubectl get pods -n otel-demo
```
```bash
kubectl -n otel-demo port-forward svc/frontend-proxy 8080:8080
