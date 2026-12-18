#!/bin/zsh
# The whole system on one Mac: mini alone -> a second "Mac" joins -> it disappears -> mini alone again.
# QWEN_DATA is the folder that qwensplit uses (-data). LAN is this Mac's address.
Q=${QWEN_DATA:-$HOME/QwenSplit}; LAN=${LAN:?give LAN=<this Mac\'s address>}; SRC=${SRC:-${0:A:h}/..}
ask() { # question -> checksum, speed
  python3 -I - "$1" <<'P'
import json,sys,time,urllib.request,hashlib
t=time.time()
b=json.dumps({"model":"qwen","messages":[{"role":"user","content":sys.argv[1]}],"max_tokens":400,"temperature":0}).encode()
try:
    r=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18113/v1/chat/completions",b,{"Content-Type":"application/json"}),timeout=180))
    m=r["choices"][0]["message"]; s=(m.get("reasoning_content") or m.get("reasoning") or "")+(m.get("content") or "")
    if len(s)<50: print("   EMPTY ANSWER", r); sys.exit()
    print(f"   answer {hashlib.md5(s.encode()).hexdigest()[:8]} in {time.time()-t:.1f} s, {r['usage']['completion_tokens']} tokens: {s[-70:]!r}")
except Exception as e: print("   NO ANSWER",repr(e))
P
}
until_log() { for i in {1..$2}; do grep -qE "$1" $Q/mini.log && return; sleep 1; done; echo "TIMEOUT waiting for: $1"; }
up() { for i in {1..90}; do curl -s -o /dev/null http://127.0.0.1:18113/v1/models && return; sleep 1; done; echo "the model does not come up"; }
free() { memory_pressure | sed -nE 's/.*free percentage: ([0-9]+)%/   free memory \1%/p'; }
S=$(sysctl -n vm.swapusage)
$Q/dist/qwensplit -data $Q -engine $SRC -lan $LAN -bits ${BITS:-4} -max-mib ${MINI:-6500} > $Q/mini.log 2>&1 & mini=$!
trap 'kill $far $mini 2>/dev/null; pkill -f "build/mlx-asm $Q"; pkill -f "QwenShare/engine/mlx-asm"' EXIT
sleep 3; up; echo "1. mini alone"; ask "Name three uses for a mutex."; free
mkdir -p $Q/macbook
eval "$(grep -o "curl -fsSk --pinnedpubkey '[^']*' https://[^ ]*/launcher" $Q/mini.log | head -1) -o $Q/macbook/start.sh"
echo "2. the other Mac pairs and joins"
HOME=$Q/macbook QWEN_MAX_MIB=${FAR:-5000} sh $Q/macbook/start.sh > $Q/far.log 2>&1 & far=$!
for i in {1..30}; do code=$(sed -nE 's/.*PAIRING CODE ([0-9]{6}).*/\1/p' $Q/far.log | tail -1); [[ -n $code ]] && break; sleep 1; done
if [[ -z $code ]]; then echo "   no code: the helper in $Q/macbook is paired from an earlier run"
else grep -q "code $code," $Q/mini.log && $Q/dist/qwensplit -data $Q approve $code || echo "THE CODES DIFFER"; fi
until_log '\[SPLIT\] layers' 400; up; ask "Name three uses for a mutex."; ask "Name three uses for a mutex."; free
echo "3. the other Mac disappears"; pkill -9 -f "$Q/macbook/QwenShare/engine"; kill -9 $far; pkill -9 -f 'worker worker'
t0=$SECONDS; n=$(grep -c 'engine started' $Q/mini.log); while [[ $(grep -c 'engine started' $Q/mini.log) == $n && $((SECONDS-t0)) -lt 60 ]]; do sleep 1; done; up; echo "   back after $((SECONDS-t0)) s"
ask "Name three uses for a mutex."; echo "swap before: $S"; echo "swap after:  $(sysctl -n vm.swapusage)"
