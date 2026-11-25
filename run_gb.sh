#!/bin/bash
cd /home/claude/wsreg
run() { OMP_NUM_THREADS=1 python3 gb_mnist.py $1 $2 runs/gb_$1_gn$2.json 500 1 >> runs/gb_$1_gn$2.log 2>&1; }
(run gray 30; run gray 20; run gray 5) &
(run sin 30; run sin 20; run sin 5) &
wait
echo ALLDONE > runs/gb_done.flag
