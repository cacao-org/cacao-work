#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
#
# Install, enable, and start the user systemd service that publishes near-realtime
# cacao-work simulation status to Firebase Realtime Database.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "${SCRIPT_DIR}/../env.sh"

SERVICE_NAME="cacao-live-status.service"
UNIT_DIR="${HOME}/.config/systemd/user"
UNIT_PATH="${UNIT_DIR}/${SERVICE_NAME}"
RTDB_URL="${CACAO_LIVE_RTDB_URL:-https://scexao-og-default-rtdb.firebaseio.com}"
ACTIVE_INTERVAL="2.0"
IDLE_INTERVAL="15.0"
ACTION="install"

usage() {
    cat <<'EOF'
Usage: install-live-status-service.sh [OPTIONS]

Install and start the user systemd service (cacao-live-status.service) that
publishes near-realtime AO simulation status to Firebase Realtime Database.

Options:
  --rtdb-url <url>          Firebase RTDB URL (default: https://scexao-og-default-rtdb.firebaseio.com)
  --active-interval <sec>   Publish interval while a sim runs (default: 2.0)
  --idle-interval <sec>     Heartbeat interval while idle (default: 15.0)
  --uninstall               Stop, disable, and remove the user systemd service
  --status                  Show current service status and recent journal logs
  -h, --help                Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --rtdb-url) RTDB_URL="$2"; shift 2 ;;
        --active-interval) ACTIVE_INTERVAL="$2"; shift 2 ;;
        --idle-interval) IDLE_INTERVAL="$2"; shift 2 ;;
        --uninstall) ACTION="uninstall"; shift ;;
        --status) ACTION="status"; shift ;;
        -h|--help) usage; exit 0 ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ "${ACTION}" == "status" ]]; then
    systemctl --user status "${SERVICE_NAME}" --no-pager || true
    echo ""
    journalctl --user -u "${SERVICE_NAME}" -n 20 --no-pager || true
    exit 0
fi

if [[ "${ACTION}" == "uninstall" ]]; then
    systemctl --user disable --now "${SERVICE_NAME}" >/dev/null 2>&1 || true
    rm -f "${UNIT_PATH}"
    systemctl --user daemon-reload
    echo "[live-status] Uninstalled ${SERVICE_NAME}."
    exit 0
fi

chmod +x "${SCRIPT_DIR}/cacao-live-status.py"
mkdir -p "${UNIT_DIR}"

LOCAL_PATH="${HOME}/.local/bin:${MILK_INSTALL_ROOT}/bin:/usr/local/bin:/usr/bin:/bin"

cat > "${UNIT_PATH}" <<EOF
[Unit]
Description=cacao-work Near-Realtime AO Simulation Status Publisher (Firebase RTDB)
After=network-online.target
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
ExecStart=${PYTHON_BIN} ${SCRIPT_DIR}/cacao-live-status.py \\
    --rtdb-url ${RTDB_URL} \\
    --active-interval ${ACTIVE_INTERVAL} \\
    --idle-interval ${IDLE_INTERVAL} \\
    --work-dir ${CACAO_WORK_ROOT}/_work \\
    --site-dir ${CACAO_WORK_ROOT}/_work/_web_site \\
    --local-json ${CACAO_WORK_ROOT}/_work/_live_status.json
Restart=always
RestartSec=5
Nice=10

[Install]
WantedBy=default.target
EOF

systemctl --user daemon-reload
systemctl --user enable --now "${SERVICE_NAME}"
systemctl --user restart "${SERVICE_NAME}"
sleep 1
systemctl --user status "${SERVICE_NAME}" --no-pager
echo ""
echo "[live-status] Installed & started ${SERVICE_NAME}."
echo "  Logs   : journalctl --user -u ${SERVICE_NAME} -f"
echo "  Status : ${SCRIPT_DIR}/install-live-status-service.sh --status"
