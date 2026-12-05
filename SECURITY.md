# Security Policy & Threat Model

## Supported Versions

| Version / Branch | Supported |
|---|---|
| `main` (current) | Yes |
| Older commits | No |

## Reporting a Vulnerability

- **Private Reporting:** Open a [GitHub Private Security Advisory](https://github.com/sanjayforgit-oss/coc_vit/security/advisories/new) rather than filing a public issue.
- **Response SLA:** Initial acknowledgment within **48 hours**; remediation target within **7 days** for critical/high findings.
- **Scope:** Local FastAPI/WebSocket server (`src/dashboard`), live bridge (`src/live`), checkpoint loading (`src/dashboard/model_loader.py`), and simulator/training code (`src/env`, `src/train`).
- **Out of Scope:** Third-party game clients/emulators, remote denial-of-service against user workstations outside loopback, or issues requiring local physical root access.
- **Safe Harbor:** Good-faith security research following this policy will not face legal action.

## Threat Model & Implemented Controls

| Asset | Threat | Mitigation | Verification Test |
|---|---|---|---|
| REST Mutating APIs (`/api/deck`, `/api/capture_template`) | CSRF, DNS rebinding, oversized bodies, spam | `TrustedHostMiddleware`, `Origin`/`Sec-Fetch-Site` check, per-process `X-CSRF-Token`, `Content-Type: application/json`, 8192-byte cap, 10 req/min rate limit | `test_security_csrf_origin_content_type_docs_and_rate_limit` |
| WebSocket `/ws/battle` | CSWSH, live click hijack, DoS | Loopback `Origin` validation (empty `Origin` rejected in live mode), `ALLOW_LIVE_CONTROL=0` default kill-switch, CSRF on `set_autoplay`, `MAX_WS_CLIENTS=4` (1013), 1024 B command cap, 10 cmd/s bucket | `test_ws_rejects_disallowed_origin`, `test_ws_real_mode_autoplay_toggle` |
| Subprocess / ADB / Win32 | Command injection, blind clicks, rogue process kill | Single audited `src/live/safe_proc.py` (`shell=False`, argv regex), `SAFE_SERIAL_RE`, Win32 pixel clamping to detected window rect, `uvicorn` cmdline check before terminate | `test_adb_mode_tap_cooldown_and_missing_binary`, `test_terminate_port_listeners` |
| Filesystem & Information Disclosure | Exposure of `logs/`, screenshots, `/docs`, stack traces | Removed `/logs` mount; allow-listed `/api/charts/{name}`; disabled `/docs`/`/redoc`/`/openapi.json` by default; `window_detected` bool only; global exception handler | `test_security_csrf_origin_content_type_docs_and_rate_limit` |
| Model Checkpoints & Budget | Tampered `.pt` weights, >10M param bypass | `checkpoints/SHA256SUMS` verification + `weights_only=True`; runtime `ValueError` `<10M` check preserved under `python -O` | `test_load_best_model_no_and_with_checkpoint`, `test_param_budget_enforced_under_optimize` |
