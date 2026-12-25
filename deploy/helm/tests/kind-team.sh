#!/usr/bin/env bash
# Virtual keys over two replicas and one Redis on a real cluster (ADR 0025): a budget counted over
# both pods, a key revoked on one and refused on the other, Redis replaced by an empty one, and a
# pod replaced.
#
# Creates its own kind cluster and deletes it at the end. Needs docker, kind, kubectl and helm, and
# network access to pull the base images. Calls no provider: the upstream is a mock in the cluster
# that bills every answer its `max_tokens`, so a request of 100 tokens costs $0.10.
set -euo pipefail
cd "$(dirname "$0")/../../.."

cluster=fp-team-$$
image=firstpass:team-test
work=$(mktemp -d)
export KUBECONFIG=$work/kubeconfig # never touches the caller's contexts
trap 'kind delete cluster --name "$cluster" >/dev/null 2>&1 || true; echo "files: $work"' EXIT
step() { printf '\n== %s\n' "$*"; }
fail() { echo "FAIL: $*" >&2; exit 1; }

step "image and cluster"
docker build -q -t "$image" .
kind create cluster --name "$cluster" --wait 120s
kind load docker-image --name "$cluster" "$image"

step "mock provider, client and redis"
cat > "$work/mock.py" <<'PY'
import http.server, json
class H(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["content-length"])))
        out = json.dumps({"id": "msg_mock", "type": "message", "role": "assistant",
            "model": req["model"], "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": req["max_tokens"]}}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)
http.server.ThreadingHTTPServer(("", 8080), H).serve_forever()
PY
kubectl create configmap mock --from-file="$work/mock.py"
password="kind-$$-$RANDOM"
kubectl apply -f - <<YAML
apiVersion: v1
kind: Pod
metadata: { name: mock, labels: { app: mock } }
spec:
  containers:
    - name: mock
      image: python:3-alpine
      command: ["python", "/m/mock.py"]
      volumeMounts: [{ name: m, mountPath: /m }]
      readinessProbe: { tcpSocket: { port: 8080 } }
  volumes: [{ name: m, configMap: { name: mock } }]
---
apiVersion: v1
kind: Service
metadata: { name: mock }
spec: { selector: { app: mock }, ports: [{ port: 8080 }] }
---
apiVersion: v1
kind: Pod
metadata: { name: client }
spec:
  containers:
    - { name: client, image: "curlimages/curl:8.10.1", command: ["sleep", "infinity"] }
---
# Keeps nothing: a new pod is an empty Redis at the same address.
apiVersion: apps/v1
kind: Deployment
metadata: { name: redis }
spec:
  selector: { matchLabels: { app: redis } }
  template:
    metadata: { labels: { app: redis } }
    spec:
      containers:
        - name: redis
          image: redis:7
          args: ["--save", "", "--appendonly", "no", "--requirepass", "$password"]
          readinessProbe: { tcpSocket: { port: 6379 } }
---
apiVersion: v1
kind: Service
metadata: { name: redis }
spec: { selector: { app: redis }, ports: [{ port: 6379 }] }
YAML
kubectl wait --for=condition=ready pod/mock pod/client --timeout=180s
kubectl rollout status deployment/redis --timeout=180s

step "install with 2 replicas and virtual keys"
kubectl create secret generic firstpass-keys \
  --from-literal=FIRSTPASS_PROMPT_SALT="kind-$$" \
  --from-literal=ANTHROPIC_API_KEY=operator-key \
  --from-literal=FIRSTPASS_REDIS_URL="redis://:$password@redis:6379/0"
cat > "$work/values.yaml" <<YAML
replicaCount: 2
image: { repository: firstpass, tag: team-test, supportsReplicas: true, pullPolicy: Never }
existingSecret: firstpass-keys
redis: { existingSecret: firstpass-keys }
env:
  - { name: FIRSTPASS_UPSTREAM_ANTHROPIC, value: "http://mock:8080" }
  - { name: FIRSTPASS_RECEIPTS, value: durable }
  - { name: FIRSTPASS_VIRTUAL_KEYS, value: "1" }
  - { name: FIRSTPASS_REQUIRE_AUTH, value: "1" }
config: |
  [[price]]
  model = "anthropic/mock"
  input_per_mtok = 0.0
  output_per_mtok = 1000.0
  [[route]]
  match = {}
  mode = "enforce"
  ladder = ["anthropic/mock"]
  gates = ["non-empty"]
YAML
helm upgrade --install fp deploy/helm/firstpass -f "$work/values.yaml"
kubectl rollout status statefulset/fp-firstpass --timeout=180s

pod() { echo "fp-firstpass-$1"; }
key() { # <ordinal> <firstpass key arguments...>
  local i=$1
  shift
  kubectl exec "$(pod "$i")" -- /usr/local/bin/firstpass key "$@"
}
# Straight to one pod by its own address: the status of one $0.10 request.
ask() { # <ordinal> <key>
  kubectl exec client -- curl -s -o /dev/null -w '%{http_code}' -H "x-api-key: $2" \
    -d '{"model":"mock","max_tokens":100,"messages":[{"role":"user","content":"hi"}]}' \
    "http://$(pod "$1").fp-firstpass-headless:8080/v1/messages"
}
# The first answer that is not 503: while the shared store is being restored every key is refused.
settled() { # <ordinal> <key>
  local got
  for _ in $(seq 120); do
    got=$(ask "$1" "$2") || got=000
    case $got in 503 | 000) sleep 1 ;; *) echo "$got"; return ;; esac
  done
  echo "$got"
}
expect() { # <want> <got> <what>
  [ "$2" = "$1" ] || fail "$3: got $2, expected $1"
}

step "a budget of \$2 is counted over both pods"
key 0 team-budget acme 1000
limits=(--rps 100000 --max-inflight 1000)
capped=$(key 1 create --tenant acme --daily-usd 2 "${limits[@]}" | tail -1)
expect 200 "$(settled 0 "$capped")" "the first request"
ok=1 refused=0
for n in $(seq 29); do
  case $(ask $((n % 2)) "$capped") in
    200) ok=$((ok + 1)) ;;
    402) refused=$((refused + 1)) ;;
    *) fail "an answer that is neither 200 nor 402" ;;
  esac
done
[ "$ok" = 20 ] && [ "$refused" = 10 ] || fail "$ok served and $refused refused, expected 20 and 10"

step "a key revoked on one pod is refused on the other"
gone=$(key 1 create --tenant acme --daily-usd 5 "${limits[@]}" | tail -1)
expect 200 "$(ask 1 "$gone")" "before the revocation"
key 0 revoke "${gone%%.*}"
expect 401 "$(ask 1 "$gone")" "after the revocation"

step "redis is replaced by an empty one"
kubectl delete pod -l app=redis --wait
kubectl rollout status deployment/redis --timeout=180s
expect 402 "$(settled 0 "$capped")" "the spent key on pod 0"
expect 402 "$(settled 1 "$capped")" "the spent key on pod 1"
expect 401 "$(settled 1 "$gone")" "the revoked key"

step "a pod is replaced"
kubectl delete "pod/$(pod 1)" --wait
# Not `kubectl wait --for=create`: kubectl only has that from 1.31.
for _ in $(seq 60); do kubectl get "pod/$(pod 1)" >/dev/null 2>&1 && break; sleep 1; done
kubectl wait --for=condition=ready "pod/$(pod 1)" --timeout=180s
expect 402 "$(settled 1 "$capped")" "the spent key on the new pod"
expect 402 "$(settled 0 "$capped")" "the spent key on the other pod"
expect 401 "$(settled 0 "$gone")" "the revoked key"
fresh=$(key 0 create --tenant acme --daily-usd 1 "${limits[@]}" | tail -1)
expect 200 "$(settled 1 "$fresh")" "a new key"

step "ok"
