#!/bin/bash
# Launch Perch 2.0 embedding extraction sharded across N GPUs (default 4).
# One process per GPU; each handles manifest rows [shard::num_shards] and shows
# its own tqdm bar (GPU0..GPU3 stacked). Output: experiments/perch_eval/shards/shard_NN.npz
#
# Run it yourself to watch progress:
#     conda run -n perch bash scripts/perch_extract_all.sh     # ~6-9 min on 4x3090
PY=/home/ravi/miniconda3/envs/perch/bin/python
N=${NUM_SHARDS:-4}
BS=${BATCH_SIZE:-16}
LIM=${LIMIT:-0}                       # >0 = debug: only first LIMIT rows per shard
cd /home/ravi/data/perch_distill || exit 1
rm -f experiments/perch_eval/shards/shard_*.npz experiments/perch_eval/shards/shard_*_spatial.npy 2>/dev/null
echo "Loading Perch 2.0 on $N GPU(s); bars appear after ~20s (model load) ..."
pids=()
for i in $(seq 0 $((N-1))); do
  CUDA_VISIBLE_DEVICES=$i TF_CPP_MIN_LOG_LEVEL=3 $PY scripts/perch_extract.py \
    --shard "$i" --num_shards "$N" --batch_size "$BS" --limit "$LIM" &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
echo ""
echo "ALL SHARDS DONE (fail=$fail) -> experiments/perch_eval/shards/"
ls -la experiments/perch_eval/shards/