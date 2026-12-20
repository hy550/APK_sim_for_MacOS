#!/bin/zsh
# Unprivileged hidden macOS RAM disk cache manager for Google apksim (Azur Lane).
# Moves ephemeral SHM (droidsim-shm-*), WebView/BrowserMetrics caches, UnityShaderCache,
# and noisy runtime telemetry/log databases into RAM to eliminate SSD wear and disk I/O,
# while preserving all persistent game data, AssetBundles, SharedPreferences, QQ login
# cookies, and account databases across launches and unexpected power loss.

set -euo pipefail

PKG="${APKSIM_PKG:-com.tencent.tmgp.bilibili.blhx}"
RAM_MB="${APKSIM_RAM_CACHE_MB:-512}"
RAM_MNT="${APKSIM_RAM_MNT:-$HOME/.apksim/ramcache}"
DEV_FILE="$HOME/.apksim/.ramcache.dev"

RUN_DIR="$HOME/.apksim/run/$PKG"
DATA_DIR="$RUN_DIR/data/data/$PKG"
SDCARD_DIR="$RUN_DIR/sdcard"
EXT_DIR="$SDCARD_DIR/Android/data/$PKG"

PERSIST_DB="$DATA_DIR/.persist_databases"
PERSIST_SDCACHE="$EXT_DIR/.persist_cache"

# Purely ephemeral WebView subdirs (Cookies, Local Storage, Preferences stay on SSD!)
WV_EPHEMERAL=(
  "IndexedDB"
  "Service Worker"
  "Shared Dictionary"
  "WebStorage"
  "shared_proto_db"
  "Session Storage"
  "blob_storage"
  "PersistentOriginTrials"
)

is_mounted() {
  mount | grep -Fq " on $RAM_MNT "
}

mount_ramdisk() {
  mkdir -p "$RAM_MNT"
  if is_mounted; then
    return 0
  fi
  local sectors=$(( RAM_MB * 2048 ))
  local dev
  # Prefer modern diskutil image attach, fallback to hdiutil if needed
  if dev=$(hdiutil attach -nomount "ram://$sectors" 2>/dev/null | awk '{print $1}'); then
    :
  else
    echo "[ramcache] failed to allocate ${RAM_MB}MB RAM disk" >&2
    return 1
  fi
  # Non-journaled HFS+ gives native POSIX mmap/unlink/flock with zero journal write amplification
  newfs_hfs -v APKSIM_RAM "$dev" >/dev/null
  mount -t hfs -o nobrowse,noatime "$dev" "$RAM_MNT"
  echo "$dev" > "$DEV_FILE"
  echo "[ramcache] mounted ${RAM_MB}MB hidden RAM disk ($dev -> $RAM_MNT)"
}

link_ephemeral_dir() {
  local target="$1"
  local ram_sub="$2"
  mkdir -p "$ram_sub"
  mkdir -p "$(dirname "$target")"
  if [ -L "$target" ]; then
    rm -f "$target"
  elif [ -d "$target" ]; then
    rm -rf "$target"
  elif [ -e "$target" ]; then
    rm -f "$target"
  fi
  ln -s "$ram_sub" "$target"
}

restore_ephemeral_dir() {
  local target="$1"
  if [ -L "$target" ]; then
    rm -f "$target"
    mkdir -p "$target"
  fi
}

sync_persist_back() {
  if ! is_mounted; then
    return 0
  fi
  # 1. Sync UnityShaderCache back to SSD backup (new compiled shaders persist across restarts)
  if [ -d "$RAM_MNT/sdcard_cache" ]; then
    mkdir -p "$PERSIST_SDCACHE"
    rsync -a --delete "$RAM_MNT/sdcard_cache/" "$PERSIST_SDCACHE/" 2>/dev/null || true
  fi
  # 2. Sync ONLY persistent account/payment databases back to SSD backup
  if [ -d "$RAM_MNT/databases" ]; then
    mkdir -p "$PERSIST_DB"
    for pat in QQUser WXUser PhoneUser TencentUnipayDB TencentUnipayIPList.db; do
      for f in "$RAM_MNT/databases/${pat}"*(N); do
        cp -p "$f" "$PERSIST_DB/" 2>/dev/null || true
      done
    done
  fi
}

cmd_start() {
  if [ ! -d "$DATA_DIR" ]; then
    echo "[ramcache] instance data dir not found yet ($DATA_DIR); skipping"
    return 0
  fi

  mount_ramdisk
  mkdir -p "$RAM_MNT/tmp" "$RAM_MNT/app_cache" "$RAM_MNT/code_cache" \
           "$RAM_MNT/sdcard_cache" "$RAM_MNT/databases" "$RAM_MNT/wv_metrics" \
           "$RAM_MNT/wv_default" "$RAM_MNT/logs"

  # 1. Copy-in/sync-back: sdcard/.../cache (UnityShaderCache)
  if [ ! -L "$EXT_DIR/cache" ] && [ -d "$EXT_DIR/cache" ]; then
    rm -rf "$PERSIST_SDCACHE"
    mv "$EXT_DIR/cache" "$PERSIST_SDCACHE"
  fi
  mkdir -p "$PERSIST_SDCACHE"
  rsync -a "$PERSIST_SDCACHE/" "$RAM_MNT/sdcard_cache/" 2>/dev/null || true
  rm -rf "$EXT_DIR/cache"
  ln -s "$RAM_MNT/sdcard_cache" "$EXT_DIR/cache"

  # 2. Copy-in/sync-back: databases (persist login DBs, keep analytics DBs in RAM only)
  if [ ! -L "$DATA_DIR/databases" ] && [ -d "$DATA_DIR/databases" ]; then
    rm -rf "$PERSIST_DB"
    mv "$DATA_DIR/databases" "$PERSIST_DB"
  fi
  mkdir -p "$PERSIST_DB"
  for pat in QQUser WXUser PhoneUser TencentUnipayDB TencentUnipayIPList.db; do
    for f in "$PERSIST_DB/${pat}"*(N); do
      cp -p "$f" "$RAM_MNT/databases/" 2>/dev/null || true
    done
  done
  rm -rf "$DATA_DIR/databases"
  ln -s "$RAM_MNT/databases" "$DATA_DIR/databases"

  # 3. Pure ephemeral app cache (captures all droidsim-shm-* + WebView HTTP/Code/GPU cache)
  link_ephemeral_dir "$DATA_DIR/cache" "$RAM_MNT/app_cache"
  link_ephemeral_dir "$DATA_DIR/code_cache" "$RAM_MNT/code_cache"

  # 4. Chromium WebView BrowserMetrics & ephemeral caches (preserve Cookies/Local Storage/Preferences!)
  local wv_dir="$DATA_DIR/app_webview"
  mkdir -p "$wv_dir/Default"
  link_ephemeral_dir "$wv_dir/BrowserMetrics" "$RAM_MNT/wv_metrics"
  rm -f "$wv_dir/BrowserMetrics-spare.pma"
  ln -s "$RAM_MNT/wv_metrics/BrowserMetrics-spare.pma" "$wv_dir/BrowserMetrics-spare.pma"
  for sub in "${WV_EPHEMERAL[@]}"; do
    local slug="${sub// /_}"
    link_ephemeral_dir "$wv_dir/Default/$sub" "$RAM_MNT/wv_default/$slug"
  done

  # 5. Ephemeral SDK heartbeat/telemetry/log directories (written every 60s on SSD otherwise)
  link_ephemeral_dir "$DATA_DIR/files/beacon" "$RAM_MNT/logs/beacon"
  link_ephemeral_dir "$SDCARD_DIR/bilibili_data" "$RAM_MNT/logs/bilibili_data"
  link_ephemeral_dir "$SDCARD_DIR/bilibili_time" "$RAM_MNT/logs/bilibili_time"
  link_ephemeral_dir "$EXT_DIR/files/tencent/mobileqq/opensdk/logs" "$RAM_MNT/logs/qq_opensdk"
  link_ephemeral_dir "$EXT_DIR/files/tbslog" "$RAM_MNT/logs/tbslog"
  link_ephemeral_dir "$RUN_DIR/data/local/tmp" "$RAM_MNT/local_tmp"
  for d in "$DATA_DIR/files"/data_209_*(N) "$DATA_DIR/files"/time_209_*(N); do
    local bn="$(basename "$d")"
    link_ephemeral_dir "$d" "$RAM_MNT/logs/$bn"
  done

  echo "[ramcache] redirected SHM, WebView/Unity caches & telemetry DBs to $RAM_MNT"
}

cmd_stop() {
  sync_persist_back

  # Restore real directories on SSD before detaching RAM disk so no dangling symlinks remain
  if [ -L "$EXT_DIR/cache" ]; then
    rm -f "$EXT_DIR/cache"
    if [ -d "$PERSIST_SDCACHE" ]; then
      mv "$PERSIST_SDCACHE" "$EXT_DIR/cache"
    else
      mkdir -p "$EXT_DIR/cache"
    fi
  fi

  if [ -L "$DATA_DIR/databases" ]; then
    rm -f "$DATA_DIR/databases"
    if [ -d "$PERSIST_DB" ]; then
      mv "$PERSIST_DB" "$DATA_DIR/databases"
    else
      mkdir -p "$DATA_DIR/databases"
    fi
  fi

  restore_ephemeral_dir "$DATA_DIR/cache"
  restore_ephemeral_dir "$DATA_DIR/code_cache"
  restore_ephemeral_dir "$DATA_DIR/app_webview/BrowserMetrics"
  [ -L "$DATA_DIR/app_webview/BrowserMetrics-spare.pma" ] && rm -f "$DATA_DIR/app_webview/BrowserMetrics-spare.pma"
  for sub in "${WV_EPHEMERAL[@]}"; do
    restore_ephemeral_dir "$DATA_DIR/app_webview/Default/$sub"
  done
  restore_ephemeral_dir "$DATA_DIR/files/beacon"
  restore_ephemeral_dir "$SDCARD_DIR/bilibili_data"
  restore_ephemeral_dir "$SDCARD_DIR/bilibili_time"
  restore_ephemeral_dir "$EXT_DIR/files/tencent/mobileqq/opensdk/logs"
  restore_ephemeral_dir "$EXT_DIR/files/tbslog"
  restore_ephemeral_dir "$RUN_DIR/data/local/tmp"
  for d in "$DATA_DIR/files"/data_209_*(N) "$DATA_DIR/files"/time_209_*(N); do
    restore_ephemeral_dir "$d"
  done

  if is_mounted; then
    umount "$RAM_MNT" 2>/dev/null || diskutil unmount force "$RAM_MNT" >/dev/null 2>&1 || true
  fi
  if [ -f "$DEV_FILE" ]; then
    local dev
    dev=$(cat "$DEV_FILE" 2>/dev/null || true)
    if [ -n "$dev" ]; then
      diskutil eject "$dev" >/dev/null 2>&1 || hdiutil detach "$dev" -force >/dev/null 2>&1 || true
    fi
    rm -f "$DEV_FILE"
  fi
  echo "[ramcache] persisted account DBs & shader cache, restored dirs, ejected RAM disk"
}

case "${1:-}" in
  start) cmd_start ;;
  sync)  sync_persist_back ;;
  stop)  cmd_stop ;;
  *)
    echo "Usage: $0 {start|sync|stop}" >&2
    exit 1
    ;;
esac
