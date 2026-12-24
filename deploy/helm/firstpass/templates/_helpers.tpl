{{- define "firstpass.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" }}
{{- end }}

{{- define "firstpass.fullname" -}}
{{- if .Values.fullnameOverride }}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" }}
{{- else if contains (include "firstpass.name" .) .Release.Name }}
{{- .Release.Name | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- printf "%s-%s" .Release.Name (include "firstpass.name" .) | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- end }}

{{- define "firstpass.selectorLabels" -}}
app.kubernetes.io/name: {{ include "firstpass.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end }}

{{- define "firstpass.labels" -}}
{{ include "firstpass.selectorLabels" . }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version }}
{{- end }}

{{- define "firstpass.serviceAccountName" -}}
{{- if .Values.serviceAccount.create }}
{{- default (include "firstpass.fullname" .) .Values.serviceAccount.name }}
{{- else }}
{{- default "default" .Values.serviceAccount.name }}
{{- end }}
{{- end }}

{{- /* "true" when more than one replica is asked for. Refuses what cannot work with several. */ -}}
{{- define "firstpass.many" -}}
{{- /* Absent under `helm upgrade --reuse-values` from a chart that had no replicaCount. */ -}}
{{- $n := kindIs "invalid" .Values.replicaCount | ternary "1" (toString .Values.replicaCount) -}}
{{- if not (regexMatch "^([1-9][0-9]{0,2}|1000)$" $n) -}}
{{- fail (printf "replicaCount must be a whole number from 1 to 1000, got %s" $n) -}}
{{- end -}}
{{- if ne $n "1" -}}
{{- if not .Values.persistence.enabled -}}
{{- fail "replicaCount above 1 needs persistence.enabled: each replica's volume holds its receipt chain, and losing one leaves the audited set incomplete" -}}
{{- end -}}
{{- if .Values.persistence.existingClaim -}}
{{- fail "replicaCount above 1 cannot use persistence.existingClaim: each replica needs its own volume, because a receipt store takes one writer" -}}
{{- end -}}
{{- $tag := .Values.image.tag | default .Chart.AppVersion -}}
{{- $name := regexReplaceAll "@sha256:[0-9a-f]{64}$" $tag "" -}}
{{- if and (regexMatch "^v?(0|[1-9][0-9]*)([.](0|[1-9][0-9]*)){0,2}([-+].*)?$" $name) (semverCompare "<0.11.1-0" $name) -}}
{{- fail (printf "replicaCount above 1 needs image.tag v0.11.1 or later, and %s is %s. Releases up to v0.11.0 ignore the replica settings, so every pod would enforce the whole of each spend cap. Until a later release is out, build the image from this source, give it a tag that is not a version number, and set image.repository, image.tag and image.supportsReplicas=true" (not (empty .Values.image.tag) | ternary "the one set" "this chart's default") $tag) -}}
{{- end -}}
{{- if not (or (ne $name $tag) (regexMatch "^v?[0-9]+[.][0-9]+[.][0-9]+([-+].*)?$" $tag) (eq (toString .Values.image.supportsReplicas) "true")) -}}
{{- fail (printf "replicaCount above 1: image.tag %s does not say which release it is, and releases up to v0.11.0 ignore the replica settings, so every pod would enforce the whole of each spend cap. Set a full version (v0.11.1 or later), pin the image (<tag>@sha256:<digest>), or, for an image built from v0.11.1 or later source, set image.supportsReplicas=true" $tag) -}}
{{- end -}}
{{- if gt (len (include "firstpass.fullname" .)) 52 -}}
{{- fail "replicaCount above 1 needs a release name of at most 52 characters: Kubernetes adds a suffix of its own to StatefulSet names. Set fullnameOverride" -}}
{{- end -}}
true
{{- end -}}
{{- end }}

{{- /* Virtual keys and the MCP gateway on several replicas share a Redis (ADR 0025). The proxy refuses
to start without it; this says so earlier, for what the values show. */ -}}
{{- define "firstpass.checkShared" -}}
{{- $redis := .Values.redis | default dict -}}
{{- $on := list -}}
{{- $inEnv := false -}}
{{- range .Values.env -}}
{{- if and (has .name (list "FIRSTPASS_VIRTUAL_KEYS" "FIRSTPASS_MCP_GATEWAY")) (not (has (toString .value | lower) (list "" "0" "false" "off" "no" "<nil>"))) -}}
{{- $on = append $on .name -}}
{{- end -}}
{{- if eq .name "FIRSTPASS_REDIS_URL" -}}
{{- $inEnv = true -}}
{{- if regexMatch "@|pass(word)?=" (toString .value) -}}
{{- fail "FIRSTPASS_REDIS_URL in env holds a credential, which would be readable in the pod spec: put the whole URL in a Secret and name it in redis.existingSecret" -}}
{{- end -}}
{{- end -}}
{{- end -}}
{{- $set := or $redis.url $redis.existingSecret -}}
{{- if and $redis.url $redis.existingSecret -}}
{{- fail "set redis.url or redis.existingSecret, not both" -}}
{{- end -}}
{{- if and $set $inEnv -}}
{{- fail "FIRSTPASS_REDIS_URL is set in env and by redis: use one" -}}
{{- end -}}
{{- if regexMatch "@|pass(word)?=" (toString $redis.url) -}}
{{- fail "redis.url holds a credential, which would be readable in the pod spec: put the whole URL in a Secret and name it in redis.existingSecret" -}}
{{- end -}}
{{- if and $on (eq (include "firstpass.many" .) "true") -}}
{{- $names := join " and " $on -}}
{{- if not (or $set $inEnv) -}}
{{- fail (printf "%s with replicaCount above 1 needs a Redis that the pods share: set redis.url or redis.existingSecret. Without it a key revoked on one pod would keep working on the others, so the pods refuse to start" $names) -}}
{{- end -}}
{{- $name := regexReplaceAll "@sha256:[0-9a-f]{64}$" (.Values.image.tag | default .Chart.AppVersion) "" -}}
{{- if and (regexMatch "^v?(0|[1-9][0-9]*)([.](0|[1-9][0-9]*)){0,2}([-+].*)?$" $name) (semverCompare "<0.12.1-0" $name) -}}
{{- fail (printf "%s with replicaCount above 1 needs an image later than v0.12.0, and image.tag is %s. Until a later release is out, build the image from this source, give it a tag that is not a version number, and set image.repository, image.tag and image.supportsReplicas=true" $names $name) -}}
{{- end -}}
{{- end -}}
{{- end }}
