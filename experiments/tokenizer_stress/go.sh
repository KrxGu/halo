export HF_DATASETS_CACHE=/tmp/fz-ds; P=/root/ws/experiments/tokenizer_stress/fuzz.py
git worktree add -f /tmp/base db5cca3f2f529557a50dc9c76d116469dfbbdb32 >/dev/null 2>&1 || git clone -q /root/ws /tmp/base && git -C /tmp/base checkout -q db5cca3f2f529557a50dc9c76d116469dfbbdb32
git -C /tmp/base log --oneline -1 | cut -c1-60
cat $P > /dev/null
for n in ${MODELS:-$(python $P names 2>/dev/null)}; do
 python $P gen $n 2>/tmp/e | grep ^GEN || tail -3 /tmp/e
 for w in full trunc_eos pack; do
  for s in base head; do d=/root/ws; [ $s = base ] && d=/tmp/base; rm -rf /tmp/fz-ds; (cd $d && python $P run $s $n $w >/tmp/o 2>&1) || { echo "RUNFAIL $s $n $w"; tail -4 /tmp/o | cut -c1-400; }; done
  python $P cmp $n $w 2>&1 | tail -5; rm -f /tmp/fuzz/$n.$w.*
 done; done
git worktree prune
