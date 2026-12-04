# Deployment and operations

## Local / development
Use the shipped precompiled web/dist. API and frontend run on one origin, so no cross-origin credentials are required. Python 3.11 or 3.12 64-bit recommended, initial installation internet required. For frontend changes: Node.js 22+ (the project was built with Node.js 24), cd web, npm ci, npm run build. Then restart FastAPI so its static mounts discover the new build. To use Vite hot reload set server proxy rewrite/host settings for your dev origin; production uses same-origin FastAPI.

## Docker
```shell
docker build -t phyto-ai:3.0 .
docker volume create phyto-data
docker run --rm -p 8501:8501 -v phyto-data:/app/storage phyto-ai:3.0
```
Production: set DATABASE_URL to a persistent PostgreSQL instance, PHYTO_COOKIE_SECURE=true behind HTTPS, and supply appropriate CPU/RAM for TensorFlow. Use a reverse proxy body-size/time limit and TLS termination; rate limiter is per process, so add infrastructure distributed limits for multi-worker production. Never put credentials in the web bundle or Git. Docker/Render examples are not deployed or cloud-tested here. Review current service plans, costs, disk, memory and security before provisioning. The Render template may require plan adjustments in the current account. Default local records use SQLite, not appropriate for ephemeral cloud filesystems. Avoid exposing the legacy Streamlit recovery-key authentication to public production.

## Database schema and migrations
api/db.py has SQLAlchemy mappings and initial idempotent migration (schema_versions version 1): users, login_sessions, fields, plants, observations, feedback, reported_observations and sensor_readings. Future schema changes require explicit versioned upgrade migrations (e.g. Alembic). Each private read/write checks owner. Deletion cascades data per account, deleting fields detaches plants. Photos are retained in database only by consent and EXIF is stripped through re-encoding. Hashes are PBKDF2-HMAC-SHA256 with per-password random salt; session token digest stored, session expiry 72h, HttpOnly SameSite strict cookie, secure flag configurable; writes reject conflicting origin. API has request and decoded image limits and a per-process rate limiter. Current implementation requires security assessment before public deployment (email verification, password recovery, abuse throttling, audit monitoring, secret rotation, trusted proxy settings, CSP and user retention policy not fully audited).

## Backups
Stop local writes, use SQLite online backup tooling or sqlite3 .backup to produce a consistent copy. Store encrypted copies of data separately, restrict access; test restore into a clean application instance. PostgreSQL: use pg_dump (custom format) and restore into a separate database with pg_restore. Never commit a database containing user metadata/photos. Rotate credentials through your provider. User can delete observations and full account. Local offline snapshots are plaintext by opt-in only and should be cleared on shared devices; server logout clears current snapshot.

## Administrator and sensors
```shell
python -m api.admin
```
Create an administrator via documented CLI with a password entered privately, never public signup. Review user feedback within Guardian. Catalog changes are version-managed in source, models installed via manifests; no browser arbitrary config/secrets editing. Sensor adapter: authenticate then POST /api/plants/{id}/sensors with numeric temperature, humidity, soil_moisture and explicit source (manual or hardware ID). Validate hardware calibration and identity before automating requests. Use /docs for API contract. No connected hardware bundled.

## Public observations and weather
Only explicit opt-in creates a coarse grid record; no names or individual time/notes shown. This is not an outbreak-surveillance service. Voluntary weather coordinates are rounded to 0.01° before requesting Open-Meteo; weather request availability depends on connectivity/provider terms. Manual environmental screen needs no external credentials. Risk factors are descriptive and not calibrated forecasts.
