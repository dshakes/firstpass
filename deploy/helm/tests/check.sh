#!/usr/bin/env bash
# Checks the chart without a cluster: at one replica it renders exactly what it rendered before
# `replicaCount` existed (the golden files), above one it renders a StatefulSet, and settings that
# cannot work with several replicas are refused. Needs helm. Run from anywhere.
set -euo pipefail
cd "$(dirname "$0")"
chart=../firstpass
fail() { echo "FAIL: $*" >&2; exit 1; }

# The chart and app versions change at every release, and Helm versions differ in the blank lines
# they leave between documents; everything else must match.
unversioned() { sed -E -e '/^[[:space:]]*$/d' -e 's/(helm\.sh\/chart: firstpass-|app\.kubernetes\.io\/version: "|image: "[^:]*:v)[0-9][^"]*/\1X/'; }
same() { # <golden file> <helm template args...>
  local golden=$1; shift
  diff <(unversioned < "$golden") <(helm template fp "$chart" "$@" | unversioned) \
    || fail "$golden: one replica no longer renders as it did"
}
same default.golden.yaml
same default.golden.yaml --set replicaCount=1
same default.golden.yaml --set replicaCount=null
same full.golden.yaml -f full-values.yaml

many=$(helm template fp "$chart" -f full-values.yaml --set replicaCount=3,image.tag=next,image.supportsReplicas=true)
has() { grep -qF -- "$1" <<<"$many" || fail "3 replicas: no '$1'"; }
has 'kind: StatefulSet'
has '  replicas: 3'
has '  serviceName: fp-firstpass-headless'
has '    whenDeleted: Retain'
has '    whenScaled: Retain'
has '  volumeClaimTemplates:'
has '                  fieldPath: metadata.name'
has 'value: "3"'
has 'clusterIP: None'
has 'kind: PodDisruptionBudget'
! grep -qE 'kind: (Deployment|PersistentVolumeClaim)$|emptyDir: \{\}.*data' <<<"$many" \
  || fail "3 replicas: still renders the single-pod objects"

refused() { # <text in the error> <helm template args...>
  local says=$1 out; shift
  if out=$(helm template fp "$chart" "$@" 2>&1); then fail "accepted: $*"; fi
  grep -qF -- "$says" <<<"$out" || fail "$*: $out"
}
refused 'needs persistence.enabled' --set replicaCount=2,image.tag=next,image.supportsReplicas=true,persistence.enabled=false
refused 'cannot use persistence.existingClaim' --set replicaCount=2,image.tag=next,image.supportsReplicas=true,persistence.existingClaim=mine
refused 'at most 52 characters' --set replicaCount=2,image.tag=next,image.supportsReplicas=true,fullnameOverride="$(printf 'a%.0s' {1..53})"
# A published image from before replicas would give every pod the whole cap.
for tag in v0.11.0 0.10.0 v0.11.0-rc1 v0.10 0.11 v0.11; do
  refused "needs image.tag v0.11.1 or later, and the one set is $tag." \
    --set replicaCount=2,image.tag="$tag"
done
# A tag that moves, or that says nothing about the release, may be such an image.
digest=sha256:$(printf 'a%.0s' {1..64})
for tag in latest main next v0.12 0.12 v1 sha-abc1234 "v0.12@sha256:short"; do
  refused "image.tag $tag does not say which release it is" \
    --set replicaCount=2,image.tag="$tag"
  helm template fp "$chart" --set replicaCount=2,image.supportsReplicas=true,image.tag="$tag" \
    >/dev/null || fail "refused an acknowledged $tag"
done
for tag in "latest@$digest" "v0.12@$digest"; do
  helm template fp "$chart" --set replicaCount=2,image.tag="$tag" >/dev/null || fail "refused $tag"
done
# Neither helps when the tag itself names an older release.
refused 'needs image.tag v0.11.1 or later' --set replicaCount=2,image.tag="v0.11.0@$digest"
refused 'needs image.tag v0.11.1 or later' \
  --set replicaCount=2,image.tag=v0.11,image.supportsReplicas=true
# One replica takes any tag, as before.
helm template fp "$chart" --set image.tag=latest >/dev/null || fail "refused latest at one replica"
# With no tag set the chart's own version decides, so this holds from the next release on too.
default=$(sed -n 's/^appVersion: "\(.*\)"$/\1/p' "$chart/Chart.yaml")
if [ "$default" = 0.11.0 ]; then
  refused "needs image.tag v0.11.1 or later, and this chart's default is" --set replicaCount=2
else
  helm template fp "$chart" --set replicaCount=2 >/dev/null || fail "refused its own $default"
fi
helm template fp "$chart" --set replicaCount=2,image.tag=v0.12.0 >/dev/null || fail "refused v0.12.0"
# Virtual keys and the MCP gateway on several replicas need a shared Redis, and a release that uses it.
two=(--set 'replicaCount=2,image.tag=next,image.supportsReplicas=true')
url=redis.url=rediss://redis:6379/0
for on in FIRSTPASS_VIRTUAL_KEYS FIRSTPASS_MCP_GATEWAY; do
  flag=(--set "env[0].name=$on" --set-string 'env[0].value=1')
  refused "$on with replicaCount above 1 needs a Redis" "${two[@]}" "${flag[@]}"
  refused 'needs an image later than v0.12.0' \
    --set replicaCount=2,image.tag=v0.12.0 "${flag[@]}" --set "$url"
  many=$(helm template fp "$chart" "${two[@]}" "${flag[@]}" --set "$url")
  has 'value: "rediss://redis:6379/0"'
  many=$(helm template fp "$chart" "${two[@]}" "${flag[@]}" --set redis.existingSecret=shared)
  has 'name: "shared"'
  has 'key: "FIRSTPASS_REDIS_URL"'
  helm template fp "$chart" "${two[@]}" "${flag[@]}" --set 'env[1].name=FIRSTPASS_REDIS_URL' \
    --set 'env[1].value=redis://r' >/dev/null || fail "refused a URL in env"
  # One replica needs none, on any release. Nor does a feature that is off.
  helm template fp "$chart" "${flag[@]}" >/dev/null || fail "$on needs redis at one replica"
  helm template fp "$chart" "${two[@]}" --set "env[0].name=$on" --set-string 'env[0].value=0' \
    >/dev/null || fail "$on=0 needs redis"
done
for with in 'redis://:secret@r:6379' 'redis://r:6379?user=u&pass=secret'; do
  refused 'redis.url holds a credential' "${two[@]}" --set "redis.url=$with"
  refused 'in env holds a credential' "${two[@]}" --set 'env[0].name=FIRSTPASS_REDIS_URL' \
    --set "env[0].value=$with"
done
# Not ready is not dead: Redis waits for a replica that is not ready, so it must not be restarted.
many=$(helm template fp "$chart" "${two[@]}" "${flag[@]}" --set "$url")
grep -A3 'livenessProbe:' <<<"$many" | grep -qF 'path: /healthz' || fail "liveness is not /healthz"
grep -A3 'readinessProbe:' <<<"$many" | grep -qF 'path: /readyz' || fail "readiness is not /readyz"
! grep -qF 'kind: NetworkPolicy' <<<"$many" || fail "a NetworkPolicy nobody asked for"
many=$(helm template fp "$chart" "${two[@]}" --set "$url,redis.networkPolicy.podLabels.app=redis" \
  --show-only templates/networkpolicy.yaml)
has '      app: redis'
has '              app.kubernetes.io/instance: fp'
has '          port: 6379'
refused 'not both' "${two[@]}" --set "$url,redis.existingSecret=x"
refused 'in env and by redis' "${two[@]}" --set "$url" --set 'env[0].name=FIRSTPASS_REDIS_URL' \
  --set 'env[0].value=redis://r'
# Values kept from a chart that had no `redis`.
helm template fp "$chart" --set redis=null >/dev/null || fail "redis=null"
for n in 0 -1 1.5 1001 two; do refused 'whole number from 1 to 1000' --set replicaCount="$n"; done
helm lint --quiet "$chart"
helm lint --quiet "$chart" --set replicaCount=3,image.tag=next,image.supportsReplicas=true
echo "ok"
