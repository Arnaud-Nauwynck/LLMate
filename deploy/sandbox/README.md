# code_interpreter sandbox image

The image of the pods LLMate creates for the `code_interpreter` tool of `/v1/responses`
(`llmate.code-interpreter.backend=kubernetes`, helm `codeInterpreter.enabled=true`).
`executor.py` is the pod's only process: it keeps one Python namespace for the life of the container and answers
`POST /exec` (Bearer token set by LLMate per pod), the file routes under `/files` (same token; paths under
`/mnt/data` only) and `GET /healthz`.

LLMate serves the OpenAI containers API on top of it (`/v1/containers`, its files and their content, owned by the API
key), copies `file_ids` into `/mnt/data` (from LLMate's own `/v1/files` store when the key uploaded them there, else read
back from `/v1/files` of an `openai-passthrough` deployment: the one that created the file, else
`llmate.openai-passthrough.default-model`), and adds `container_file_citation` annotations when the
answer names a file the code wrote. Limits: `llmate.code-interpreter.max-file-bytes` (25 MB, as the multipart limit)
and `max-files` (1000 listed per container).

`/v1/files` is served by LLMate itself (in `llmate.store`, owned by the API key) when no `openai-passthrough` deployment
is named for the request: no `x-llmate-model` header, no `model` part and no `default-model`. `llmate.files.mode`:
`auto` (default), `native` (always the store) or `passthrough` (always forwarded); `llmate.files.max-bytes` (25 MB),
`max-files-per-owner` (1000), `default-ttl-seconds` (30 days; `expires_after` overrides it). A container id LLMate does not know is forwarded to the passthrough
deployment, so OpenAI containers stay reachable.

```bash
podman build -t registry.example.com/llmate-sandbox:1 deploy/sandbox   # or docker build
podman push registry.example.com/llmate-sandbox:1
# then pin it by digest: codeInterpreter.image=registry.example.com/llmate-sandbox@sha256:...
```

A registry on the machine is enough for a local cluster: run one on the kind network and pin both images by digest.

```bash
podman run -d --name llmate-registry --network kind -p 127.0.0.1:5001:5000 docker.io/library/registry:2
podman build -t localhost:5001/llmate-sandbox:1 deploy/sandbox
podman push --tls-verify=false --digestfile sandbox.digest localhost:5001/llmate-sandbox:1
# the node pulls through the registry's address on the kind network (plain HTTP: see "Limits on a rooted node")
helm upgrade --install llm deploy/helm/llmate \
  --set codeInterpreter.enabled=true \
  --set codeInterpreter.image=<registry-ip>:5000/llmate-sandbox@$(cat sandbox.digest)
```

Checked on the rooted kind node: LLMate (its own image also pinned by digest) created the sandbox pod with
`<registry-ip>:5000/llmate-sandbox@sha256:…`, the code ran under gVisor (`4.19.0-gvisor`, uid 10001), and an allocation
over `memory_limit=1g` came back to the model as "the sandbox container ran out of memory (limit 1Gi)", 4 s after
the request including the pod start.

## Hosted `shell` tool

The same pods serve the Responses `shell` tool with a `container_auto` or `container_reference` environment
(`POST /shell`, same token): each command runs as its own `/bin/sh -c` in `/mnt/data` (own process group, stdin closed;
the group is killed when the command ends or times out), so only files in `/mnt/data` survive between commands, and they
are shared with `code_interpreter`. It adds no capability Python does not already have in the pod; the pod hardening is the
control. Limits: `llmate.code-interpreter.exec-timeout-seconds` per command, `shell-max-commands` (20) per call and
`shell-max-output-chars` (16000) per stream and command. `network_policy` other than disabled and `skills` are refused. Files the commands create are recorded as container files, as for Python.

## Nodes

- A RuntimeClass named `gvisor` (helm `codeInterpreter.runtimeClassName`) whose handler is gVisor's `runsc`
  (or Kata). LLMate puts it on every sandbox pod.
- The CNI must enforce NetworkPolicy: the chart's policy is what denies all egress (DNS, internet, metadata IP,
  API server, other pods).
- Set kubelet `podPidsLimit` (or `--pod-max-pids`) on the nodes that run sandbox pods: it cannot be set per pod.
- Memory limits are enforced through cgroups: do not run runsc with `ignore-cgroups` in production.

## Trying it on kind with gVisor

What was run to check the backend end to end (kind v0.33, node image with containerd 2.3, gVisor release-20261214.0):

```bash
# gVisor into the kind node (release tarball from storage.googleapis.com/gvisor/releases/release/<version>/x86_64/)
podman cp runsc kind-control-plane:/usr/local/bin/
podman cp containerd-shim-runsc-v1 kind-control-plane:/usr/local/bin/
podman cp gvisor-bin kind-control-plane:/usr/local/bin/gvisor-bin     # sidecars runsc needs (gvisor_sentry ...)
podman exec kind-control-plane sh -c 'cat >> /etc/containerd/config.toml <<EOF
[plugins."io.containerd.grpc.v1.cri".containerd.runtimes.runsc]
  runtime_type = "io.containerd.runsc.v1"
  [plugins."io.containerd.grpc.v1.cri".containerd.runtimes.runsc.options]
    TypeUrl = "io.containerd.runsc.v1.options"
    ConfigPath = "/etc/containerd/runsc.toml"
EOF
printf "[runsc_config]\n  ignore-cgroups = \"true\"\n" > /etc/containerd/runsc.toml   # rootless podman only
systemctl restart containerd'
kubectl apply -f - <<EOF
apiVersion: node.k8s.io/v1
kind: RuntimeClass
metadata: {name: gvisor}
handler: runsc
EOF

# images into the node, no registry
podman build -t localhost/llmate-sandbox:dev deploy/sandbox
podman save localhost/llmate-sandbox:dev | podman exec -i kind-control-plane ctr -n k8s.io images import -
```

Under rootless podman, runsc cannot set up the pod's cgroups ("configuring device cgroup: ... operation not
permitted") and needs `ignore-cgroups`, which also means memory limits are not enforced there.

LLMate itself ran from the chart (`codeInterpreter.enabled=true`) against a fake OpenAI-compatible chat model that
asks `llmate_python` to run the user's text. Results:

| Check | Result |
|---|---|
| pod runs under gVisor | kernel `4.19.0-gvisor`, uid 10001, request about 2.5 s including pod start |
| Pod Security `restricted` on the namespace | pod admitted |
| exec round trip, error traceback with user frames only | ok |
| matplotlib figure | returned as `image` output (data URL) |
| egress: DNS, 1.1.1.1, 8.8.8.8 tcp/udp, 169.254.169.254, kube-dns, API server | all blocked (open from a pod outside the namespace) |
| ingress to the executor from a pod other than LLMate | blocked |
| root fs, `/opt/llmate`, home | read-only; `/tmp` and `/mnt/data` writable |
| service account token, capabilities, no_new_privs, seccomp | none, `CapEff 0`, `1`, filter |
| ResourceQuota | counts the live pod (pods, limits.cpu, limits.memory) |
| pod deleted at the end of the response | ok, also when the request is cancelled |
| exec timeout (60 s) | call `incomplete`, "Execution stopped after 60 seconds", executor exits, pod deleted |
| readiness while code runs | stays Ready (the executor answers `/healthz` during an execution) |
| `memory_limit=1g` | not enforced on this rootless setup (see above) |

## Limits on a rooted node

Checked on a rooted kind node (kind on rootful podman, gVisor release-20261214.0 without `ignore-cgroups`, kubelet
`podPidsLimit: 256`, the image pulled by digest from a plain-HTTP registry on the kind network):

| Check | Result |
|---|---|
| `memory_limit` | enforced: under a 256Mi limit the executor is OOM-killed at about 224 MiB allocated; the pod ends `Failed`, container `OOMKilled`, exit 137 |
| fork bomb | contained: the sandbox ends (exit 128) after 100–150 forks, when its sentry threads reach the pod's 256 pids; node `PIDPressure` stays False |
| how LLMate reports an OOM kill | the killed gVisor sandbox does not reset the `/exec` connection, which would hang until the exec timeout; LLMate reads the pod status every 2 s while code runs (`/exec` and `/shell`), cancels the call as soon as the container is terminated and answers "the sandbox container ran out of memory (limit …) and was stopped" (a connection that fails outright, or times out, is checked the same way) |
| `kubectl port-forward` to a sandbox pod | does not work under gVisor (its netstack is not the pod netns); LLMate talks to the pod IP, as it should |

A registry on a kind node needs the plain-HTTP host in containerd:

```bash
mkdir -p /etc/containerd/certs.d/<registry>:5000
printf 'server = "http://<registry>:5000"\n[host."http://<registry>:5000"]\n  capabilities = ["pull","resolve"]\n' \
  > /etc/containerd/certs.d/<registry>:5000/hosts.toml
# and in /etc/containerd/config.toml: [plugins."io.containerd.grpc.v1.cri".registry] config_path = "/etc/containerd/certs.d"
systemctl restart containerd
```
