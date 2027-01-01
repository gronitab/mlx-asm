#!/bin/zsh
# make mac-rehearsal: rehearsal.sh on this Mac, in its own data folder, with links to the model files.
# MODELS is a folder that holds the model files; nothing is written there. REH is the data folder.
# APP is a built QwenSplit.app: the rehearsal then runs its programs, and builds none.
# LAN is this Mac's address (default: the address of en0 or en1). Ports 18111-18113 must be free.
set -u
ROOT=${0:A:h:h}
REH=${REH:-/Volumes/Projects/tmp/mlx-asm-rehearsal}
LAN=${LAN:-$(ipconfig getifaddr en0 || ipconfig getifaddr en1)}
[[ -n ${MODELS:-} && -n $LAN ]] || { echo "give MODELS=<folder with the model files>, and LAN if en0 and en1 have none"; exit 1; }
busy() { lsof -nP -iTCP:18111-18113 -sTCP:LISTEN }
if busy; then echo "ports 18111-18113 are in use: the rehearsal needs them"; exit 1; fi
mkdir -p $REH/models
link() { # name, place in REH
  local f=$(find -L $MODELS -maxdepth 2 -name $1 -type f | head -1)
  [[ -n $f ]] || { echo "no $1 in the model folder"; ls -la $MODELS; exit 1; }
  ln -sfn $f $REH/$2
}
for n in Qwen4-35B-A3B-Q8_0-0000{1,2,3}-of-00003.gguf dflash.gguf; do link $n models/$n; done
link q4a.bin q4a.bin
echo "--- the data folder"; ls -la $REH $REH/models
rm -rf $REH/dist
if [[ -n ${APP:-} ]]; then
  R=${APP:A}/Contents/Resources SRC=$R/mlx-asm
  [[ -x $R/dist/qwensplit && -x $SRC/build/mlx-asm ]] || { echo "no programs in $APP"; exit 1; }
  ln -s $R/dist $REH/dist
  codesign -dvv $R/dist/mlx-asm 2>&1 | grep -E 'flags|Authority|TeamIdentifier'
else
  SRC=$ROOT
  DIST=$REH/dist SRC=$SRC sh $ROOT/qwensplit/build.sh > $REH/build.log 2>&1 || { tail -30 $REH/build.log; exit 1; }
fi
echo "--- rehearsal, LAN $LAN, $(sysctl -n machdep.cpu.brand_string)"
QWEN_DATA=$REH LAN=$LAN SRC=$SRC zsh $ROOT/qwensplit/rehearsal.sh
rc=$?
sleep 5
echo "--- what is left"
left=0
pgrep -fl "$REH" && left=1
pgrep -fl "dns-sd -R qwensplit-" && left=1
if busy; then left=1; fi
if (( left )); then echo "SOMETHING IS STILL RUNNING"; else echo "nothing from the rehearsal runs; ports 18111-18113 are free"; fi
echo "--- the logs are in mac-rehearsal-mini.txt and mac-rehearsal-far.txt"
cp $REH/mini.log mac-rehearsal-mini.txt; cp $REH/far.log mac-rehearsal-far.txt
exit $(( rc || left ))
