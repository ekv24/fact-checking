"""Initialize credentials for the private Langfuse Compose project, once."""

import os
from pathlib import Path
import secrets
import stat


ENV_FILE = Path(__file__).resolve().with_name(".env")


def new_credentials():
    return {
        "POSTGRES_PASSWORD": secrets.token_hex(24),
        "CLICKHOUSE_PASSWORD": secrets.token_hex(24),
        "MINIO_ROOT_PASSWORD": secrets.token_hex(24),
        "REDIS_AUTH": secrets.token_hex(24),
        "NEXTAUTH_SECRET": secrets.token_hex(32),
        "SALT": secrets.token_hex(32),
        "ENCRYPTION_KEY": secrets.token_hex(32),
        "LANGFUSE_INIT_ORG_ID": "sverka-local",
        "LANGFUSE_INIT_PROJECT_ID": "sverka",
        "LANGFUSE_INIT_PROJECT_PUBLIC_KEY": "pk-lf-" + secrets.token_hex(16),
        "LANGFUSE_INIT_PROJECT_SECRET_KEY": "sk-lf-" + secrets.token_hex(32),
        "LANGFUSE_INIT_USER_EMAIL": "local@sverka.test",
        "LANGFUSE_INIT_USER_PASSWORD": "Sf9-" + secrets.token_urlsafe(24),
    }


def main():
    settings = new_credentials()
    try:
        fd = os.open(ENV_FILE, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        if not stat.S_ISREG(ENV_FILE.lstat().st_mode):
            raise SystemExit("Expected a regular file at infra/langfuse/.env")
        ENV_FILE.chmod(0o600)
        present = {key for line in ENV_FILE.read_text(encoding="utf-8").splitlines()
                   for key, _, value in [line.partition("=")] if value.strip()}
        missing = settings.keys() - present
        if missing:
            raise SystemExit("Missing settings in infra/langfuse/.env — " + ", ".join(sorted(missing)))
        print("Keeping existing credentials in infra/langfuse/.env")
        return
    with os.fdopen(fd, "w", encoding="utf-8") as file:
        for key, value in settings.items():
            file.write(f"{key}={value}\n")
    print("Created private credentials in infra/langfuse/.env")


if __name__ == "__main__":
    main()
