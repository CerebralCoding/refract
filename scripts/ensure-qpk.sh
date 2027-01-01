#!/bin/sh
# Ensure Quickpack (`qpk`) is installed and sync/verify upstream TurboNAX kernels.
#
# Usage:
#   ./scripts/ensure-qpk.sh                  # install qpk if missing, sync & verify locked deps
#   ./scripts/ensure-qpk.sh --install-only   # install qpk if missing, do not run qpk install/verify
#
# Environment overrides:
#   REFRACT_SKIP_QPK=1      Skip installation and kernel sync cleanly
#   QPK_INSTALL_DIR=<dir>   Install directory for qpk (default: $HOME/.local/bin)
#   QPK_ENDPOINT=<ep>       Target Quickpack endpoint (default: metal)
#   QPK_INSTALLER_URL=<url> Override signed Quicksilver installer URL
set -eu

if [ "${REFRACT_SKIP_QPK:-0}" = "1" ] || [ "${REFRACT_QPK_ACTIVE:-0}" = "1" ]; then
  exit 0
fi

INSTALL_ONLY=0
for arg in "$@"; do
  case "$arg" in
    --install-only)
      INSTALL_ONLY=1
      ;;
    -h|--help)
      sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      printf 'ensure-qpk.sh: unknown argument: %s\n' "$arg" >&2
      exit 2
      ;;
  esac
done

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
INSTALL_DIR="${QPK_INSTALL_DIR:-$HOME/.local/bin}"
ENDPOINT="${QPK_ENDPOINT:-metal}"
INSTALLER_URL="${QPK_INSTALLER_URL:-https://raw.githubusercontent.com/quicksilver-ai/quicksilver/main/scripts/install-qpk.sh}"

find_qpk() {
  if command -v qpk >/dev/null 2>&1; then
    command -v qpk
    return 0
  fi
  if [ -x "$INSTALL_DIR/qpk" ]; then
    printf '%s\n' "$INSTALL_DIR/qpk"
    return 0
  fi
  if [ -x /opt/homebrew/bin/qpk ]; then
    printf '%s\n' /opt/homebrew/bin/qpk
    return 0
  fi
  return 1
}

QPK_BIN=""
if QPK_BIN=$(find_qpk); then
  :
else
  printf 'ensure-qpk.sh: qpk not found; installing signed release into %s\n' "$INSTALL_DIR" >&2
  if ! command -v curl >/dev/null 2>&1; then
    printf 'ensure-qpk.sh: curl is required to install qpk (or install manually via `brew install quicksilver-ai/tap/qpk`).\n' >&2
    exit 1
  fi
  TMP_INSTALLER=$(mktemp "${TMPDIR:-/tmp}/install-qpk.XXXXXX.sh")
  cleanup() {
    rm -f "$TMP_INSTALLER"
  }
  trap cleanup EXIT INT TERM
  curl -fsSL "$INSTALLER_URL" -o "$TMP_INSTALLER"
  QPK_INSTALL_DIR="$INSTALL_DIR" sh "$TMP_INSTALLER" --no-modify-path
  cleanup
  trap - EXIT INT TERM

  if ! QPK_BIN=$(find_qpk); then
    printf 'ensure-qpk.sh: qpk installation succeeded but binary was not found in PATH or %s\n' "$INSTALL_DIR" >&2
    exit 1
  fi
fi

QPK_DIR=$(dirname "$QPK_BIN")
case ":$PATH:" in
  *":$QPK_DIR:"*) ;;
  *) PATH="$QPK_DIR:$PATH"; export PATH ;;
esac

if [ "$INSTALL_ONLY" -eq 1 ]; then
  "$QPK_BIN" --version
  exit 0
fi

cd "$REPO_ROOT"
export REFRACT_QPK_ACTIVE=1

if [ -f quickpack.lock ]; then
  "$QPK_BIN" install --frozen --endpoint "$ENDPOINT"
else
  "$QPK_BIN" install --endpoint "$ENDPOINT"
fi
"$QPK_BIN" verify --endpoint "$ENDPOINT"
