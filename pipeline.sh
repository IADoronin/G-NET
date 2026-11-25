set -e
cd /home/claude/wsreg
D=/home/claude/data/omniglot28.pt
while ! grep -q "^done" runs/zoo_train.log; do sleep 20; done
python3 zoo.py $D bg 40 16 200 runs/zoo_val.pt 300 > runs/zoo_val.log 2>&1
python3 zoo.py $D ev 100 8 200 runs/zoo_new.pt 0 > runs/zoo_new.log 2>&1
python3 pretrain.py $D runs/backbone.pt > runs/pretrain.log 2>&1
python3 train_f.py runs/zoo_train.pt inv 0 runs/f_inv_untrained.pt > runs/f_inv_untrained.log 2>&1
python3 train_f.py runs/zoo_train.pt inv 3000 runs/f_inv.pt > runs/f_inv.log 2>&1
python3 train_f.py runs/zoo_train.pt plain 3000 runs/f_plain.pt > runs/f_plain.log 2>&1
for f in f_inv_untrained f_inv f_plain; do for z in zoo_val zoo_new; do python3 eval_f.py runs/$f.pt runs/$z.pt; done; done > runs/eval_f.log 2>&1
echo PIPELINE_DONE >> runs/eval_f.log
