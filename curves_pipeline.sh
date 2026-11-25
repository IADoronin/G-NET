set -e
cd /home/claude/wsreg
D=/home/claude/data/omniglot28.pt
M="b0,l2:30,l2:300,b3head,proj:runs/j3_d8_F.pt,proj:runs/j3_d32_F.pt,proj:runs/j3_d128_F.pt"
python3 curves3.py $D "$M" runs/curves3_n2.json 2 > runs/curves3_n2.log 2>&1
python3 curves3.py $D "$M" runs/curves3_n16.json 16 > runs/curves3_n16.log 2>&1
echo DONE > runs/curves3_done.flag
