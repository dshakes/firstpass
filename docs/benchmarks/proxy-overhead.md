# Proxy overhead (mock upstream)

This is **not** a real-provider measurement. It bounds what the proxy itself adds when the
upstream answers instantly.

```
cargo test --release -p firstpass-proxy --test end_to_end proxy_overhead_benchmark -- --ignored --nocapture
```

Method: an in-process mock Anthropic upstream and the real proxy app, both on loopback. One
enforce rung, gates `["non-empty"]`, non-streaming, 4096-byte prompt and 4096-byte answer. 2000
sequential requests after 100 warmup, each sent once direct to the mock and once through the
proxy, interleaved. The difference column is the difference of the two percentiles, not a
percentile of per-request differences. It includes the second loopback hop and the trace write
running in the background. No TLS, no network, no concurrency, no model-backed gates.

Sample, 2026-12-22, Apple M4 Max (16 cores, 128 GB), macOS 26.6, release profile:

| | direct | via proxy | difference |
|---|---|---|---|
| p50 | 46 us | 131 us | 85 us |
| p95 | 73 us | 190 us | 117 us |
| p99 | 91 us | 239 us | 148 us |
