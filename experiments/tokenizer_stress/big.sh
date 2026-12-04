export HF_DATASETS_CACHE=/tmp/fz-ds; F=/mnt/halo/wilhand/fw/sample/10BT/000_00000.parquet; P=/root/ws/experiments/tokenizer_stress/big.py
git worktree add -f /tmp/base db5cca3f2f529557a50dc9c76d116469dfbbdb32 >/dev/null 2>&1 || { [ -d /tmp/base ] || git clone -q /root/ws /tmp/base; git -C /tmp/base checkout -q db5cca3f2f529557a50dc9c76d116469dfbbdb32; }
[ -f $F ] || python -c "from huggingface_hub import hf_hub_download as d; d('HuggingFaceFW/fineweb-edu', 'sample/10BT/000_00000.parquet', repo_type='dataset', local_dir='/mnt/halo/wilhand/fw')" 2>&1 | tail -1
for n in "$@"; do
 for s in base head; do d=/root/ws; [ $s = base ] && d=/tmp/base; rm -rf /tmp/fz-ds; (cd $d && python $P $s $n $F 2>&1 | grep -E "^(BIGRUN|Traceback|[A-Za-z]*Error)" | cut -c1-300); done
 python $P cmp $n 2>&1 | grep -E "^(BIG|Traceback|[A-Za-z]*Error)"
done
