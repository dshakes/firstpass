#!/usr/bin/env bash
# Several replicas on a real cluster (ADR 0022): install with 3, send traffic, delete a pod, scale to
# 2, export all three volumes, and verify them against a published manifest.
#
# Creates its own kind cluster and deletes it at the end; the exports stay in a temporary directory
# whose path it prints. Needs docker, kind, kubectl and helm, and network access to pull the base
# images. Calls no provider: the upstream is a mock in the cluster.
set -euo pipefail
cd "$(dirname "$0")/../../.."

cluster=fp-replicas-$$
image=firstpass:replicas-test
work=$(mktemp -d)
export KUBECONFIG=$work/kubeconfig # never touches the caller's contexts
trap 'kind delete cluster --name "$cluster" >/dev/null 2>&1 || true; echo "files: $work"' EXIT
step() { printf '\n== %s\n' "$*"; }
fail() { echo "FAIL: $*" >&2; exit 1; }

step "image and cluster"
docker build -q -t "$image" .
kind create cluster --name "$cluster" --wait 120s
kind load docker-image --name "$cluster" "$image"

step "mock provider"
cat > "$work/mock.py" <<'PY'
import http.server, json
class H(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["content-length"])))
        out = json.dumps({"id": "msg_mock", "type": "message", "role": "assistant",
            "model": req["model"], "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn", "usage": {"input_tokens": 1, "output_tokens": 1}}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)
http.server.ThreadingHTTPServer(("", 8080), H).serve_forever()
PY
kubectl create configmap mock --from-file="$work/mock.py"
kubectl apply -f - <<'YAML'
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
YAML
kubectl wait --for=condition=ready pod/mock pod/client --timeout=180s

step "install with 3 replicas"
cat > "$work/values.yaml" <<YAML
image: { repository: firstpass, tag: replicas-test, supportsReplicas: true, pullPolicy: Never }
existingSecret: firstpass-keys
env:
  - { name: FIRSTPASS_UPSTREAM_ANTHROPIC, value: "http://mock:8080" }
  - { name: FIRSTPASS_RECEIPTS, value: durable }
config: |
  [[price]]
  model = "anthropic/mock"
  input_per_mtok = 1.0
  output_per_mtok = 1.0
  [[route]]
  match = {}
  mode = "enforce"
  ladder = ["anthropic/mock"]
  gates = ["non-empty"]
YAML
kubectl create secret generic firstpass-keys --from-literal=FIRSTPASS_PROMPT_SALT="kind-$$"
deploy() { # <replicas>
  helm upgrade --install fp deploy/helm/firstpass -f "$work/values.yaml" --set replicaCount="$1"
  kubectl rollout status statefulset/fp-firstpass --timeout=180s
}
deploy 3

pod() { echo "fp-firstpass-$1"; }
# Straight to each pod by its own address, so every replica is known to have receipts.
traffic() { # <requests> <ordinals...>
  local n=$1 i r
  shift
  for i in "$@"; do
    for ((r = 0; r < n; r++)); do
      kubectl exec client -- curl -fsS -o /dev/null -H 'x-api-key: k' \
        -d '{"model":"mock","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}' \
        "http://$(pod "$i").fp-firstpass-headless:8080/v1/messages"
    done
  done
}

step "traffic, then a pod is deleted and comes back to its own chain"
traffic 10 0 1 2
kubectl delete "pod/$(pod 1)" --wait
# Not `kubectl wait --for=create`: kubectl only has that from 1.31.
for _ in $(seq 60); do kubectl get "pod/$(pod 1)" >/dev/null 2>&1 && break; sleep 1; done
kubectl wait --for=condition=ready "pod/$(pod 1)" --timeout=180s
traffic 10 0 1 2
sleep 2 # receipts are written after the answer is sent

step "publish the manifest"
for i in 0 1 2; do
  kubectl exec "$(pod "$i")" -- /usr/local/bin/firstpass checkpoint
done | tee "$work/manifest.txt"
[ "$(grep -c '^firstpass-checkpoint v1 traces@fp-firstpass-[012] 20 ' "$work/manifest.txt")" = 3 ] \
  || fail "expected 20 receipts on each of three chains"

step "scale to 2: the third volume stays"
deploy 2
# An older kubectl calls an already deleted pod an error.
kubectl wait --for=delete "pod/$(pod 2)" --timeout=120s 2>/dev/null \
  || ! kubectl get "pod/$(pod 2)" >/dev/null 2>&1 || fail "the scaled-away replica is still running"
kubectl get "pvc/data-$(pod 2)" >/dev/null || fail "the scaled-away replica's volume is gone"
traffic 5 0 1
sleep 2

step "export all three chains"
for i in 0 1; do
  kubectl exec "$(pod "$i")" -- /usr/local/bin/firstpass export > "$work/$i.jsonl"
done
kubectl apply -f - <<YAML
apiVersion: v1
kind: Pod
metadata: { name: export-2 }
spec:
  restartPolicy: Never
  securityContext: { runAsUser: 65532, runAsGroup: 65532, fsGroup: 65532 }
  containers:
    - name: export
      image: $image
      imagePullPolicy: Never
      command: ["/usr/local/bin/firstpass", "export"]
      env: [{ name: FIRSTPASS_DB, value: /data/firstpass.db }]
      volumeMounts: [{ name: data, mountPath: /data }]
  volumes: [{ name: data, persistentVolumeClaim: { claimName: "data-$(pod 2)" } }]
YAML
# Not `kubectl wait --for=jsonpath`: kubectl only has that from 1.23.
for _ in $(seq 120); do
  [ "$(kubectl get pod/export-2 -o jsonpath='{.status.phase}')" = Succeeded ] && break
  sleep 1
done
# Its log lines (an unset-salt warning) are not receipts.
kubectl logs export-2 | grep '^{"trace_id"' > "$work/2.jsonl"

step "verify"
verify() {
  docker run --rm --network none -v "$work:/w:ro" --entrypoint /usr/local/bin/firstpass "$image" \
    verify --checkpoint /w/manifest.txt "$@"
}
verify --file /w/0.jsonl --file /w/1.jsonl --file /w/2.jsonl || fail "the whole set does not verify"
code=0
verify --file /w/0.jsonl --file /w/1.jsonl || code=$?
[ "$code" = 5 ] || fail "leaving out the scaled-away replica exited $code, expected 5"

step "ok"
