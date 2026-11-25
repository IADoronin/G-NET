cd /home/claude/wsreg

export OMP_NUM_THREADS=1
for a in res16 gres16_30_20 res6 gres16_10_10 res4; do
  python3 task_cls.py fmnist $a 6 runs/cls_fmnist_$a.json > runs/cls_fmnist_$a.log 2>&1
done
echo done > runs/resnet_done.flag
python3 task_cls.py fmnist gres16_30_20 6 runs/cls_fmnist_gres16_30_20_r.json > runs/cls_fmnist_gres16_30_20_r.log 2>&1
python3 task_cls.py fmnist res16 6 runs/cls_fmnist_res16_r.json > runs/cls_fmnist_res16_r.log 2>&1
