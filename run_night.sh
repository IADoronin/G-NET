cd /home/claude/wsreg
export OMP_NUM_THREADS=1
ACT=sin python3 gb_mnist.py sin 30 runs/gbact_sin_gn30.json 220 1 > runs/gbact_sin_gn30.log 2>&1
ACT=sin python3 gb_mnist.py gray 30 runs/gbact_gray_gn30.json 220 1 > runs/gbact_gray_gn30.log 2>&1
for a in u32 g32_30_20 u14 g32_10_10 u8; do
  python3 task_seg.py $a 10 runs/seg_$a.json > runs/seg_$a.log 2>&1
done
for d in mnist fmnist; do
  for a in conv64 g64_30_20_siren conv16 g64_10_10_siren conv8; do
    python3 task_cls.py $d $a 8 runs/cls_${d}_$a.json > runs/cls_${d}_$a.log 2>&1
  done
done
echo done > runs/night_done.flag
