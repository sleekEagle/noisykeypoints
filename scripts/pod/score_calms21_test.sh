#!/bin/bash
# Score the paper's CalMS21 runs on the 10 no-cable test videos (eval_calms21.py --test-data).
# Needs /root/data/CalMS21_bkind/test (from /workspace/data/calms21_test_nocable.tar). Log: /workspace/logs/score_calms21_test.log
set -u
cd /workspace/noisykeypoints
TEST=/root/data/CalMS21_bkind/test
if [ ! -d $TEST/mouse071_task1_annotator1 ]; then
  mkdir -p /root/data/CalMS21_bkind && tar -xf /workspace/data/calms21_test_nocable.tar -C /root/data/CalMS21_bkind
fi
EV="python scripts/eval_calms21.py --test-data $TEST --workers 12"
R=/workspace/runs
MAIN=$(cd $R && ls -d CalMS21_clean_s1 CalMS21_{blur,h264,sp,pg}_ssim*_s* CalMS21_ct4_* CalMS21_fgp0*_* CalMS21_fgp03_* CalMS21_fgp1_* CalMS21_jakab_* 2>/dev/null \
       | grep -v -e killed -e crashed | while read r; do [ -f $R/$r/checkpoint.pth.tar ] && echo $r; done)
# skip runs still training
for r in $MAIN; do
  if pgrep -f "kaggle_${r}.yaml" >/dev/null; then echo "skip (training): $r"; continue; fi
  $EV --run $r --runs $R
done
OLD=$(cd /root/ckpts && ls -d CalMS21_*)
$EV --run $OLD --runs /root/ckpts --summary $R/eval_test_summary.tsv
for r in CalMS21_fomm_clean_s1 CalMS21_fomm_pg_ssim98_s1 CalMS21_fomm_pg_ssim95_s1; do
  python scripts/extract_fomm_calms21.py --run $r --data $TEST --out-name fomm_keypoints_test.npz --workers 12
  $EV --run $r --runs $R --keypoints $R/$r/fomm_keypoints.npz $R/$r/fomm_keypoints_test.npz --out $R/$r/eval_test
done
echo ALL DONE
