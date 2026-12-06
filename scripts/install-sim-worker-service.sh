#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
#
# Install, manage, pause, or uninstall the user systemd service that executes
# approved web-queued AO3k+SCExAO simulations on scexaoda.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "${SCRIPT_DIR}/../env.sh"

SERVICE_NAME="cacao-sim-worker.service"
UNIT_DIR="${HOME}/.config/systemd/user"
UNIT_PATH="${UNIT_DIR}/${SERVICE_NAME}"
PAUSE_FILE="${HOME}/.config/cacao-sim-worker/paused"
RTDB_URL="${CACAO_LIVE_RTDB_URL:-https://scexao-og-default-rtdb.firebaseio.com}"
FIREBASE_PROJECT_ID="${FIREBASE_PROJECT:-scexao-og}"
FIREBASE_SITE_ID="${FIREBASE_HOSTING_SITE:-scexao-og}"
CHANNEL_EXPIRES="${CACAO_SIM_CHANNEL_EXPIRES:-30d}"
IDLE_GRACE="60"
MAX_WALL_SEC="1500"
ACTION="install"

usage() {
    cat <<'EOF'
Usage: install-sim-worker-service.sh [OPTIONS]

Install and start the user systemd service (cacao-sim-worker.service) that pulls
validated collaborator simulation requests from Firebase RTDB, yields to local
workstation runs, executes full 10s AO3k+SCExAO runs on scexaoda, and deploys
30-day auto-expiring Firebase Hosting preview channels.

Options:
  --rtdb-url <url>          Firebase RTDB URL (default: https://scexao-og-default-rtdb.firebaseio.com)
  --project <id>            Firebase project ID (default: scexao-og)
  --site-id <id>            Firebase Hosting site ID (default: scexao-og)
  --channel-expires <dur>   Preview channel expiration (default: 30d)
  --idle-grace <sec>        Idle grace seconds after local sim ends (default: 60)
  --max-wall-sec <sec>      Hard wall-clock kill timeout per job (default: 1500)
  --pause                   Pause web job execution (current job finishes cleanly)
  --resume                  Resume web job execution
  --status                  Show systemd service status and recent journal logs
  --uninstall               Stop, disable, and remove the user systemd service
  -h, --help                Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --rtdb-url) RTDB_URL="$2"; shift 2 ;;
        --project) FIREBASE_PROJECT_ID="$2"; shift 2 ;;
        --site-id) FIREBASE_SITE_ID="$2"; shift 2 ;;
        --channel-expires) CHANNEL_EXPIRES="$2"; shift 2 ;;
        --idle-grace) IDLE_GRACE="$2"; shift 2 ;;
        --max-wall-sec) MAX_WALL_SEC="$2"; shift 2 ;;
        --pause) ACTION="pause"; shift ;;
        --resume) ACTION="resume"; shift ;;
        --status) ACTION="status"; shift ;;
        --uninstall) ACTION="uninstall"; shift ;;
        -h|--help) usage; exit 0 ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ "${ACTION}" == "status" ]]; then
    if [[ -f "${PAUSE_FILE}" ]]; then
        echo "[sim-worker] PAUSED locally (${PAUSE_FILE}): $(cat "${PAUSE_FILE}")"
    else
        echo "[sim-worker] Active (not paused locally)"
    fi
    systemctl --user status "${SERVICE_NAME}" --no-pager || true
    echo ""
    journalctl --user -u "${SERVICE_NAME}" -n 25 --no-pager || true
    exit 0
fi

if [[ "${ACTION}" == "pause" ]]; then
    "${PYTHON_BIN}" "${SCRIPT_DIR}/sim-queue-admin.py" --rtdb-url "${RTDB_URL}" pause
    exit 0
fi

if [[ "${ACTION}" == "resume" ]]; then
    "${PYTHON_BIN}" "${SCRIPT_DIR}/sim-queue-admin.py" --rtdb-url "${RTDB_URL}" resume
    exit 0
fi

if [[ "${ACTION}" == "uninstall" ]]; then
    systemctl --user disable --now "${SERVICE_NAME}" >/dev/null 2>&1 || true
    rm -f "${UNIT_PATH}"
    systemctl --user daemon-reload
    echo "[sim-worker] Uninstalled ${SERVICE_NAME}."
    exit 0
fi

chmod +x "${SCRIPT_DIR}/cacao-sim-worker.py" "${SCRIPT_DIR}/sim-queue-admin.py"
mkdir -p "${UNIT_DIR}"

LOCAL_PATH="${HOME}/.local/bin:${MILK_INSTALL_ROOT}/bin:/usr/local/bin:/usr/bin:/bin"

cat > "${UNIT_PATH}" <<EOF
[Unit]
Description=cacao-work Web Simulation Queue Worker (scexaoda -> 30d Preview Channels)
After=network-online.target cacao-live-status.service
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=${CACAO_WORK_ROOT}
Environment=PATH=${LOCAL_PATH}
Environment=MILK_INSTALL_ROOT=${MILK_INSTALL_ROOT}
Environment=MILK_INSTALLDIR=${MILK_INSTALL_ROOT}
Environment=MILK_ROOT=${MILK_INSTALL_ROOT}
Environment=LD_LIBRARY_PATH=${MILK_INSTALL_ROOT}/lib
Environment=CACAO_WORK_ROOT=${CACAO_WORK_ROOT}
Environment=CACAO_LIVE_RTDB_URL=${RTDB_URL}
Environment=FIREBASE_PROJECT=${FIREBASE_PROJECT_ID}
Environment=FIREBASE_HOSTING_SITE=${FIREBASE_SITE_ID}
ExecStart=${PYTHON_BIN} ${SCRIPT_DIR}/cacao-sim-worker.py \\
    --rtdb-url ${RTDB_URL} \\
    --project ${FIREBASE_PROJECT_ID} \\
    --site-id ${FIREBASE_SITE_ID} \\
    --channel-expires ${CHANNEL_EXPIRES} \\
    --idle-grace ${IDLE_GRACE} \\
    --max-wall-sec ${MAX_WALL_SEC} \\
    --work-runs-dir ${CACAO_WORK_ROOT}/_work/_web_runs
Restart=always
RestartSec=10
Nice=5
KillMode=mixed
TimeoutStopSec=30

[Install]
WantedBy=default.target
EOF

systemctl --user daemon-reload
systemctl --user enable --now "${SERVICE_NAME}"
systemctl --user restart "${SERVICE_NAME}"
sleep 1
systemctl --user status "${SERVICE_NAME}" --no-pager
echo ""
echo "[sim-worker] Installed & started ${SERVICE_NAME}."
echo "  Logs   : journalctl --user -u ${SERVICE_NAME} -f"
echo "  Status : ${SCRIPT_DIR}/install-sim-worker-service.sh --status"
echo "  Pause  : ${SCRIPT_DIR}/install-sim-worker-service.sh --pause"
echo "  Admin  : ${SCRIPT_DIR}/sim-queue-admin.py requests"
