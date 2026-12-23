#!/usr/bin/env bash
# Checks the chart without a cluster: at one replica it renders exactly what it rendered before
# `replicaCount` existed (the golden files), above one it renders a StatefulSet, and settings that
# cannot work with several replicas are refused. Needs helm. Run from anywhere.
set -euo pipefail
cd "$(dirname "$0")"
chart=../firstpass
fail() { echo "FAIL: $*" >&2; exit 1; }

# The chart and app versions change at every release; everything else must match.
unversioned() { sed -E 's/(helm\.sh\/chart: firstpass-|app\.kubernetes\.io\/version: "|image: "[^:]*:v)[0-9][^"]*/\1X/'; }
same() { # <golden file> <helm template args...>
  local golden=$1; shift
  diff <(unversioned < "$golden") <(helm template fp "$chart" "$@" | unversioned) \
    || fail "$golden: one replica no longer renders as it did"
}
same default.golden.yaml
same default.golden.yaml --set replicaCount=1
same default.golden.yaml --set replicaCount=null
same full.golden.yaml -f full-values.yaml

many=$(helm template fp "$chart" -f full-values.yaml --set replicaCount=3,image.tag=next)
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
refused 'needs persistence.enabled' --set replicaCount=2,image.tag=next,persistence.enabled=false
refused 'cannot use persistence.existingClaim' --set replicaCount=2,image.tag=next,persistence.existingClaim=mine
refused 'at most 52 characters' --set replicaCount=2,image.tag=next,fullnameOverride="$(printf 'a%.0s' {1..53})"
# A published image from before replicas would give every pod the whole cap.
for tag in v0.11.0 0.10.0 v0.11.0-rc1; do
  refused "needs image.tag v0.11.1 or later, and the one set is $tag." \
    --set replicaCount=2,image.tag="$tag"
done
# With no tag set the chart's own version decides, so this holds from the next release on too.
default=$(sed -n 's/^appVersion: "\(.*\)"$/\1/p' "$chart/Chart.yaml")
if [ "$default" = 0.11.0 ]; then
  refused "needs image.tag v0.11.1 or later, and this chart's default is" --set replicaCount=2
else
  helm template fp "$chart" --set replicaCount=2 >/dev/null || fail "refused its own $default"
fi
helm template fp "$chart" --set replicaCount=2,image.tag=v0.12.0 >/dev/null || fail "refused v0.12.0"
for n in 0 -1 1.5 1001 two; do refused 'whole number from 1 to 1000' --set replicaCount="$n"; done
helm lint --quiet "$chart"
helm lint --quiet "$chart" --set replicaCount=3,image.tag=next
echo "ok"
