#!/bin/zsh
# Two processes on this Mac as the two halves. usage: split_test.sh <layer> <draft> <prompt> [tokens]
# MID=<k> adds a third process in the middle (MLXASM-6): layers 0..layer-1, layer..k-1 and k..39. It also
# links on port PORT2 (default 18114).
# Prints the checksum of the answer, the speed and the round trips. A guard stops both if memory gets tight.
Q=${QWEN_DIR:?the folder with models/, q4a.bin and room for logs}; cd "${0:h}/.."
export MLXASM_TARGET_Q4=$(( ${BITS:-4} == 4 )) MLXASM_Q4_CACHE=$Q/q4a.bin MLXASM_TEMP=${TEMP_:-0} MLXASM_SEED=7 MLXASM_NO_ADAPT_SKIP=1 MLXASM_CTX=2048 MLXASM_EXPERT_CACHE_MIB=${CACHE:-2560}
run() { exec nice -n 5 ./build/mlx-asm ${M:-$Q/models}/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf --backend metal --draft ${M:-$Q/models}/dflash.gguf --draft-n $1 -p "$2" -n $3 }
if [[ $1 != 0 && -n $MID ]]; then
  (MLXASM_SPLIT_FIRST=$MID MLXASM_NO_PLE_WARM=1 MLXASM_SPLIT_CONNECT=127.0.0.1:${PORT2:-18114} run 0 x 4 > $Q/far2.out 2>&1) & far2=$!
  (MLXASM_SPLIT_FIRST=$1 MLXASM_NO_PLE_WARM=1 MLXASM_SPLIT_LISTEN=127.0.0.1:${PORT2:-18114} MLXASM_SPLIT_LAYER=$MID \
    MLXASM_SPLIT_CONNECT=127.0.0.1:18111 run 0 x 4 > $Q/far.out 2>&1) & far=$!
  export MLXASM_SPLIT_LISTEN=127.0.0.1:18111 MLXASM_SPLIT_LAYER=$1
elif [[ $1 != 0 ]]; then
  (F=$Q; M=$Q/models; [[ -n $FAR ]] && { F=$FAR; M=$FAR; export MLXASM_SPLIT_FIRST=$1 MLXASM_Q4_CACHE=$FAR/q4a.bin MLXASM_NO_PLE_WARM=1 }; MLXASM_SPLIT_CONNECT=127.0.0.1:18111 run 0 x 4 > $Q/far.out 2>&1) & far=$!
  export MLXASM_SPLIT_LISTEN=127.0.0.1:18111 MLXASM_SPLIT_LAYER=$1
fi
(run $2 "$3" ${4:-120} > $Q/near.out 2> $Q/near.err) & near=$!
s0=$(sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9]+).*/\1/'); low=100
while kill -0 $near 2>/dev/null; do sleep 1
  f=$(memory_pressure | sed -nE 's/.*free percentage: ([0-9]+)%/\1/p'); s=$(sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9]+).*/\1/')
  (( f < low )) && low=$f
  if (( f < 12 || s - s0 > 1500 )); then echo "GUARD free $f% swap +$((s-s0))"; kill $near $far $far2 2>/dev/null; fi
done
wait $near; echo "layer $1 draft $2: exit $? $(md5 -q $Q/near.out) free $low% $(grep -oE 'decode: [0-9.]+ tok/s|mean [0-9.]+' $Q/near.err | tr '\n' ' ')"
grep -E '^\[SPLIT\] (prompt|answer|lost|the)' $Q/near.err; [[ -n $far ]] && { sleep 1; kill $far $far2 2>/dev/null; grep -vE 'ready|layers|mapped|EXPERTS|Loaded|TARGET' $Q/far.out | tail -3 }
