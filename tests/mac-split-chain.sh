#!/bin/zsh
# make mac-split-chain: tests/split_test.sh with the real model, alone and in three processes (MLXASM-6).
# MODELS is a folder that holds the model files; nothing is written there. D is the work folder, with
# links to the model files and the logs. The two checksums must be the same. Ports 18111 and 18114 must be free.
set -u
ROOT=${0:A:h:h}
D=${D:-/Volumes/Projects/tmp/mlx-asm-split-chain}
P=${CHAIN_PROMPT:-Name three uses for a mutex.}
[[ -n ${MODELS:-} ]] || { echo "give MODELS=<folder with the model files>"; exit 1; }
busy() { lsof -nP -iTCP:18111 -iTCP:18114 -sTCP:LISTEN }
if busy; then echo "port 18111 or 18114 is in use"; exit 1; fi
mkdir -p $D/models
link() { # name, place in D
  local f=$(find -L $MODELS -maxdepth 2 -name $1 -type f | head -1)
  [[ -n $f ]] || { echo "no $1 in the model folder"; exit 1; }
  ln -sfn $f $D/$2
}
for n in Qwen4-35B-A3B-Q8_0-0000{1,2,3}-of-00003.gguf dflash.gguf; do link $n models/$n; done
link q4a.bin q4a.bin
cd $ROOT
echo "--- $(sysctl -n machdep.cpu.brand_string), swap before: $(sysctl -n vm.swapusage)"
a=$(QWEN_DIR=$D zsh tests/split_test.sh 0 3 "$P" 120 | tee /dev/stderr | grep -oE '[0-9a-f]{32}' | head -1)
b=$(QWEN_DIR=$D MID=27 zsh tests/split_test.sh 13 3 "$P" 120 | tee /dev/stderr | grep -oE '[0-9a-f]{32}' | head -1)
echo "--- swap after: $(sysctl -n vm.swapusage)"
for f in near.err far.out far2.out; do [[ -f $D/$f ]] && cp $D/$f mac-split-chain-$f.txt; done
sleep 2
left=0
pgrep -fl "$D" && left=1
if busy; then left=1; fi
(( left )) && echo "SOMETHING IS STILL RUNNING"
echo "alone $a, three processes $b"
[[ -n $a && $a == $b && $left == 0 ]]
