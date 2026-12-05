# Security Policy & Threat Model

## Scope & Architecture
This project runs **locally on the user's workstation or local container** (`127.0.0.1:8000`) to simulate Clash Royale matches and mirror/control a local Clash Royale window.

## Implemented Controls

1. **Web & Transport Security (`src/dashboard/app.py`, `src/dashboard/security.py`, `src/dashboard/routes.py`, `src/dashboard/streaming.py`, `src/dashboard/static/*`)**
   - **No `'unsafe-inline'` CSP:** All JavaScript and CSS live in external static files (`/static/app.js`, `/static/styles.css`); `Content-Security-Policy` enforces `default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'`.
   - **Cross-Origin Isolation & Hardening Headers:** Sends `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Resource-Policy: same-origin`, `Permissions-Policy: camera=(), geolocation=(), microphone=()`, and `Referrer-Policy: strict-origin-when-cross-origin`.
   - **No Permissive CORS:** Cross-origin API access is disabled (no `CORSMiddleware`).
   - **WebSocket Origin Validation (CSWSH Defense):** `/ws/battle` validates the `Origin` header via `_is_allowed_ws_origin` (loopback `localhost`, `127.0.0.1`, `::1` only) and closes disallowed external origins with code `1008` before handshake acceptance.
   - **Bounded Inputs & Safe Errors:** `/api/deck` and `/api/capture_template` enforce Pydantic length/range limits (`min_length=8, max_length=8`, `card_name` <= 40 chars, `slot` in `0..3`), reject oversized POST bodies (`> 8192` bytes -> `413`), and never return raw exception strings or tracebacks. Only `logs/` and `static/` are mounted (`checkpoints/` and `data/` are never exposed over HTTP).

2. **Subprocess, Win32 & ADB Execution (`src/live/adb_controller.py`, `src/live/screen_capture.py`, `src/live/auto_launcher.py`, `src/live/win32.py`)**
   - **No Shell Execution:** All subprocess invocations use fixed argument lists (`shell=False`), resolving binaries via `shutil.which("adb")` or `sys.executable`.
   - **ADB Serial Validation:** `SAFE_SERIAL_RE` (`^[A-Za-z0-9.:_-]{1,64}$`) rejects shell metacharacters or option injection in both `ADBController` and `ScreenCapture`.
   - **Platform-Guarded Win32 Calls:** All `ctypes.windll` / `WINFUNCTYPE` windowing and click calls are isolated in `src/live/win32.py` behind `sys.platform == "win32"` guards.
   - **Safe Process Cleanup:** `auto_launcher.py` terminates prior dashboard listeners via `psutil.net_connections()` instead of inline PowerShell scripts.

3. **Runtime Integrity & Container Hardening (`Dockerfile`, `docker-compose.yml`)**
   - Parameter budget checks (`<10M` parameters) use explicit `ValueError` exceptions rather than `assert`, preserving enforcement under `python -O`.
   - Containers run as non-root `appuser` (`/usr/sbin/nologin`), publish ports only on `127.0.0.1`, drop new privileges (`no-new-privileges:true`), and mount root filesystems `read_only: true` with `/tmp` tmpfs.
