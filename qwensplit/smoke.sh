#!/bin/sh
# A controller without the model, on the test ports: `qwensplit status` while it runs, then SIGTERM.
# The engine is a stand-in that sleeps, so nothing loads the model. See docs/app.md (MLXASM-4).
# It checks that the status sees the controller and the loaded model, and that after SIGTERM the
# lock, the engine and dns-sd are gone.
set -u
export QWEN_TEST_ENGINE_PORT=${QWEN_TEST_ENGINE_PORT:-18211} QWEN_TEST_WEB_PORT=${QWEN_TEST_WEB_PORT:-18212} \
  QWEN_TEST_CHAT_PORT=${QWEN_TEST_CHAT_PORT:-18213}
D=$(mktemp -d "${TMPDIR:-/tmp}/qwensplit-smoke.XXXXXX")
trap 'kill $pid 2>/dev/null; rm -rf "$D"' EXIT
mkdir -p "$D/engine/build" "$D/data/models" "$D/share"
printf '#!/bin/sh\nexec sleep 600\n' > "$D/engine/build/mlx-asm"
chmod 755 "$D/engine/build/mlx-asm"
for f in Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf dflash.gguf; do echo stand-in > "$D/data/models/$f"; done
echo stand-in > "$D/data/q4a.bin"
(cd "$(dirname "$0")" && go build -o "$D/qwensplit" .) || exit 1
Q="$D/qwensplit -data $D/data -share $D/share"
fail=0
check() { if eval "$2"; then echo "ok: $1"; else echo "FAIL: $1"; fail=1; fi; }

$Q -engine "$D/engine" -lan 127.0.0.1 -bits 4 > "$D/log" 2>&1 &
pid=$!
sleep 6
$Q status > "$D/running.json"
echo "--- status while it runs"; cat "$D/running.json"
check "the status shows the controller" "grep -q '\"Role\": \"controller\"' '$D/running.json'"
check "the command for a helper uses the test port" "grep -q ':$QWEN_TEST_WEB_PORT/launcher' '$D/running.json'"
if grep -q 'too little free memory' "$D/running.json"; then
  echo "note: this Mac has too little free memory now, so no engine runs; the engine checks are skipped"
else
  eng=$(pgrep -P $pid sleep)
  check "the stand-in engine runs" "[ -n '$eng' ]"
  check "the status shows the 4-bit experts as loaded" "grep -A3 '\"ID\": \"q4\"' '$D/running.json' | grep -q '\"InUse\": true'"
  check "remove refuses the loaded model" "! $Q remove q4 2>/dev/null"
fi
dns=$(pgrep -P $pid dns-sd)
check "dns-sd advertises" "[ -n '$dns' ]"
check "a second controller on the folder is refused" "! $Q -engine '$D/engine' -lan 127.0.0.1 -bits 4 >/dev/null 2>&1"

kill -TERM $pid
wait $pid
echo "--- exit code after SIGTERM: $?"
$Q status > "$D/stopped.json"
check "the status shows no controller" "! grep -q '\"Controller\"' '$D/stopped.json'"
check "the lock is free: a new controller could start" "! grep -A3 '\"ID\": \"q4\"' '$D/stopped.json' | grep -q '\"InUse\": true'"
check "the stand-in engine is gone" "[ -z '${eng:-}' ] || ! kill -0 ${eng:-0} 2>/dev/null"
check "dns-sd is gone" "[ -n '$dns' ] && ! kill -0 $dns 2>/dev/null"
check "remove works now" "$Q remove q4"
echo "--- the log of the controller"; cat "$D/log"
exit $fail
