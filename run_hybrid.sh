cd /home/claude/wsreg
export OMP_NUM_THREADS=1
ACT=hybrid python3 gb_mnist.py sin 30 runs/gbact_sin_gn30_hyb.json 220 1 > runs/gbact_sin_gn30_hyb.log 2>&1
ACT=hybrid python3 gb_mnist.py gray 30 runs/gbact_gray_gn30_hyb.json 220 1 > runs/gbact_gray_gn30_hyb.log 2>&1
