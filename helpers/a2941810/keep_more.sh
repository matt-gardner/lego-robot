#!/bin/bash
# Keeps every saved state of the running learning test, which overwrites its own file. usage: keep_more.sh UNTIL-HH:MM(UTC)
cd "$(dirname "$0")"; mkdir -p kept-more; LAST=
while [ "$(date -u +%H:%M)" \< "$1" ]; do
  NOW=$(stat -f %m learn-lie-more.pt 2>/dev/null)
  if [ -n "$NOW" ] && [ "$NOW" != "$LAST" ]; then
    sleep 6; [ "$(stat -f %m learn-lie-more.pt)" = "$NOW" ] || { sleep 6; NOW=$(stat -f %m learn-lie-more.pt); }
    cp -p learn-lie-more.pt "kept-more/$(date -u -r "$NOW" +%H%M%S).pt" && LAST=$NOW && echo "$(date -u +%T) kept"
  fi; sleep 3
done
