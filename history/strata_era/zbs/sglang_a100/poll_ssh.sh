#!/bin/bash
# poll control tunnel until sshd is back; up to 40 min
for i in $(seq 1 80); do
  if timeout 12 ssh -i /home/<USER>/zbs/handoff_ssh/id_ed25519 -o BatchMode=yes -o ConnectTimeout=8 <POD> 'echo ALIVE' 2>/dev/null | grep -q ALIVE; then
    echo "$(date -u +%H:%M:%S) RECOVERED"; exit 0
  fi
  echo "$(date -u +%H:%M:%S) down"
  sleep 30
done
echo "$(date -u +%H:%M:%S) GAVE_UP"; exit 1
