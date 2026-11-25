cd /home/claude/wsreg
while pgrep -f "ftc_sweep1.json" > /dev/null; do sleep 30; done
EPC=1 STEPS=150 EVAL_EVERY=25 OMP_NUM_THREADS=1 python3 ft_cnn.py runs/p2_conv64_964all.pt gd:1e-3,gd:3e-3,gd10:3e-3 val runs/ftc_gd64.json > runs/ftc_gd64.log 2>&1
EPC=1 STEPS=150 EVAL_EVERY=25 LR_BODY=1e-4 OMP_NUM_THREADS=1 python3 ft_cnn.py runs/g64_10_10_siren.pt head,gblr:1e-3,gbfull val runs/ftc_g10.json > runs/ftc_g10.log 2>&1
