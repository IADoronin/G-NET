cd /home/claude/wsreg
while pgrep -f "run_plain.sh" > /dev/null; do sleep 30; done
for a in conv16 conv8 conv64; do
  EPC=1 STEPS=150 EVAL_EVERY=25 OMP_NUM_THREADS=1 python3 ft_cnn.py runs/m_${a}_964.pt lr:1e-4 val runs/ftc_m_${a}.json > runs/ftc_m_${a}.log 2>&1
done
