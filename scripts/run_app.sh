#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."

if [[ -n "${DOCTOR_PYTHON:-}" ]]; then
    doctor_python="$DOCTOR_PYTHON"
elif [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
    doctor_python="$VIRTUAL_ENV/bin/python"
else
    doctor_python=python3
fi

if ! "$doctor_python" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)'; then
    echo "Требуется Python 3.11 или новее. Активируйте подходящее виртуальное окружение." >&2
    exit 1
fi
if ! "$doctor_python" -c 'import streamlit'; then
    echo "Установите зависимости в активном окружении: python -m pip install -e '.[doctor]'" >&2
    exit 1
fi

if [[ -z "${DOCTOR_API_URL:-}" ]]; then
    if ! docker compose version >/dev/null 2>&1 || ! docker info >/dev/null 2>&1; then
        echo "Запустите Docker Desktop и повторите команду." >&2
        exit 1
    fi
    export API_PORT="${DOCTOR_API_PORT:-${API_PORT:-8000}}"
    export DOCTOR_API_URL="http://127.0.0.1:$API_PORT"
    "$doctor_python" scripts/prepare.py
    echo "Запускаю PostgreSQL и FastAPI. Первая сборка может занять несколько минут."
    docker compose up --build -d api
fi

export DOCTOR_API_URL
printf 'Проверяю API: %s\n' "$DOCTOR_API_URL"
if ! "$doctor_python" - <<'PYTHON'
import os
import time
import urllib.error
import urllib.request

url = os.environ["DOCTOR_API_URL"].rstrip("/") + "/health"
deadline = time.monotonic() + 180
while time.monotonic() < deadline:
    try:
        with urllib.request.urlopen(url, timeout=3) as response:
            if response.status == 200:
                print("API готов. Запускаю кабинет врача.")
                break
    except (urllib.error.URLError, TimeoutError, OSError):
        pass
    time.sleep(2)
else:
    raise SystemExit("API не готов за 180 секунд. Проверьте адрес и docker compose logs --tail 60 api.")
PYTHON
then
    exit 1
fi

# Containers keep running after Ctrl+C; docker compose down preserves database data.
exec "$doctor_python" -m streamlit run doctor_ui/main.py --server.address 127.0.0.1 --server.port "${DOCTOR_UI_PORT:-8502}" --theme.base light --theme.backgroundColor '#ffffff' --theme.secondaryBackgroundColor '#f3f5f8' --theme.textColor '#17233c' --theme.primaryColor '#2764bf' --client.toolbarMode minimal --browser.gatherUsageStats false
