#!/bin/bash
# Run a command; kill it if internal free disk < MIN_DISK_MB or system free memory % < MIN_FREE_PCT.
# macOS only (uses memory_pressure). Usage: scripts/memory_watchdog.sh <cmd...>
MIN_DISK_MB=${MIN_DISK_MB:-2500}; MIN_FREE_PCT=${MIN_FREE_PCT:-12}
"$@" & pid=$!
while kill -0 $pid 2>/dev/null; do
  disk=$(df -k /System/Volumes/Data | awk 'NR==2{print int($4/1024)}')
  free=$(memory_pressure | awk -F': ' '/free percentage/{gsub("%","",$2); print int($2)}')
  if [ "$disk" -lt "$MIN_DISK_MB" ] || [ "$free" -lt "$MIN_FREE_PCT" ]; then
    echo "WATCHDOG: killing $pid (internal free ${disk} MB, memory free ${free}%)" >&2
    kill $pid; sleep 5; kill -9 $pid 2>/dev/null; exit 137
  fi
  sleep 5
done
wait $pid
