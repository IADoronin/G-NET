cd /home/claude/wsreg
while pgrep -f "ftc_g10.json" > /dev/null; do sleep 30; done
export STEPS=150 EVAL_EVERY=25 OMP_NUM_THREADS=1 LR_BODY=1e-4
python3 ft_cnn.py runs/g64_30_20_siren.pt gbfull test runs/ftt_g30_full.json > runs/ftt_g30_full.log 2>&1
python3 ft_cnn.py runs/g64_10_10_siren.pt gblr:1e-3 test runs/ftt_g10_gb.json > runs/ftt_g10_gb.log 2>&1
python3 ft_cnn.py runs/g64_10_10_siren.pt gbfull test runs/ftt_g10_full.json > runs/ftt_g10_full.log 2>&1
python3 ft_cnn.py runs/m_conv8_964.pt lr:1e-4 test runs/ftt_m_conv8.json > runs/ftt_m_conv8.log 2>&1
