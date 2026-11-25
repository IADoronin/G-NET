set -e
cd /home/claude/wsreg
D=/home/claude/data/omniglot28.pt
python3 joint3.py $D 32 runs/j3_d32 80 6 4 200 > runs/j3_d32.log 2>&1
python3 fewshot3.py $D "b0,l2:300,b3head,proj:runs/j3_d32_F.pt" runs/fs3_a.json > runs/fs3_a.log 2>&1
python3 joint3.py $D 8 runs/j3_d8 80 6 4 200 > runs/j3_d8.log 2>&1
python3 joint3.py $D 128 runs/j3_d128 80 6 4 200 > runs/j3_d128.log 2>&1
python3 fewshot3.py $D "proj:runs/j3_d8_F.pt,proj:runs/j3_d128_F.pt" runs/fs3_b.json > runs/fs3_b.log 2>&1
echo J3_DONE > runs/j3_done.flag
