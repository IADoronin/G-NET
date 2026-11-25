cd /home/claude/wsreg
LR=3e-3 OMP_NUM_THREADS=1 python3 pretrain2.py g64_30_20_siren 1 60 runs/g64_30_20_siren.pt 964 > runs/g64_30_20_siren.log 2>&1
LR=3e-3 OMP_NUM_THREADS=1 python3 pretrain2.py g64_10_10_siren 1 60 runs/g64_10_10_siren.pt 964 > runs/g64_10_10_siren.log 2>&1
