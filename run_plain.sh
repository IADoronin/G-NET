cd /home/claude/wsreg
while pgrep -f "g64_10_10_siren" > /dev/null; do sleep 30; done
for a in conv64 conv16 conv8; do
  OMP_NUM_THREADS=1 python3 pretrain2.py $a 1 60 runs/m_${a}_964.pt 964 > runs/m_${a}_964.log 2>&1
done
