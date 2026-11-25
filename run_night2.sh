cd /home/claude/wsreg
export OMP_NUM_THREADS=1
python3 task_cls.py fmnist sgres16_60_30 6 runs/cls_fmnist_sgres16_60_30.json > runs/cls_fmnist_sgres16_60_30.log 2>&1
python3 task_cls.py fmnist g64_30_20_siren 24 runs/cls_fmnist_g64_30_20_siren_e24.json > runs/cls_fmnist_g64_30_20_siren_e24.log 2>&1
python3 task_cls.py fmnist conv16 24 runs/cls_fmnist_conv16_e24.json > runs/cls_fmnist_conv16_e24.log 2>&1
