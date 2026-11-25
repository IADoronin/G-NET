cd /home/claude/wsreg
export STEPS=150 EVAL_EVERY=25 OMP_NUM_THREADS=1 LR_BODY=1e-4
python3 ft_cnn.py runs/m_conv64_964.pt lr:1e-4 test runs/ftt_m_conv64.json > runs/ftt_m_conv64.log 2>&1
python3 ft_cnn.py runs/g64_30_20_siren.pt gblr:1e-4 test runs/ftt_g30_gb.json > runs/ftt_g30_gb.log 2>&1
python3 ft_cnn.py runs/m_conv16_964.pt lr:1e-4 test runs/ftt_m_conv16.json > runs/ftt_m_conv16.log 2>&1
