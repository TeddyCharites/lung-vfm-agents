# Shared helpers for the download scripts. Source it, do not run it.
set -euo pipefail

resolve_data_dir() {
  # Same precedence as lungvfm.config: environment > .env > default. Only the DATA_DIR line of
  # .env is read.
  local env_file
  env_file="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/.env"
  if [ -z "${DATA_DIR:-}" ] && [ -f "$env_file" ]; then
    DATA_DIR=$(grep -E '^DATA_DIR=' "$env_file" | tail -1 | cut -d= -f2- | tr -d '"' || true)
  fi
  DATA_DIR="${DATA_DIR:-$HOME/datasets}"
  DATA_DIR="${DATA_DIR/#\~/$HOME}"
  case "$DATA_DIR" in /*) DATA_DIR=$(realpath -m "$DATA_DIR");; esac
  case "$DATA_DIR" in
    /mnt/*) echo "DATA_DIR=$DATA_DIR is under /mnt/ (slow, and the C: drive may be full). Aborting." >&2; exit 1;;
    /*) ;;
    *) echo "DATA_DIR must be an absolute path, got '$DATA_DIR'." >&2; exit 1;;
  esac
  mkdir -p "$DATA_DIR"
}

# require_cmd <command> [install hint]: stop early if a tool the script needs is missing
require_cmd() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "Missing command '$1'. ${2:-Install it first.}" >&2
    exit 1
  }
}

# require_space <directory> <bytes needed>
require_space() {
  local avail
  avail=$(df --output=avail -B1 "$1" | tail -1 | tr -d ' ')
  if [ "$avail" -lt "$2" ]; then
    echo "Not enough free space in $1: need $(( $2 / 1000000000 )) GB, have $(( avail / 1000000000 )) GB." >&2
    exit 1
  fi
}
