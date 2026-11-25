#!/bin/bash
cd /home/claude/wsreg
B=runs/gbo_sin_h30_body.pt
OMP_NUM_THREADS=1 python3 curves4.py /home/claude/data/omniglot28.pt "gbhead:$B+aug,gbfull:$B+aug,gbhead:$B" runs/c4_test_n2_gb_a.json 2 40 0 > runs/c4_test_n2_gb_a.log 2>&1 &
OMP_NUM_THREADS=1 python3 curves4.py /home/claude/data/omniglot28.pt "b3full+aug,gbz:$B+aug" runs/c4_test_n2_gb_b.json 2 40 0 > runs/c4_test_n2_gb_b.log 2>&1 &
wait
