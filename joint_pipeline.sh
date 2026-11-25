set -e
cd /home/claude/wsreg
D=/home/claude/data/omniglot28.pt
for L in ${LAMBDAS:-1 10}; do
  python3 joint.py $D $L runs/joint_l$L 300 8 200 > runs/joint_l$L.log 2>&1
  for z in zoo_val zoo_new; do python3 eval_f.py runs/joint_l${L}_F.pt runs/$z.pt; done > runs/joint_l${L}_evalf.log 2>&1
  python3 diag.py $D runs/joint_l${L}_F.pt > runs/joint_l${L}_diag.log 2>&1
  python3 fewshot.py $D runs/joint_l${L}_zoo.pt runs/joint_l${L}_F.pt val 10 2 "r1:30,r1:100,r2proj:30,r2proj:100,r2kde:3,r2kde:10" runs/joint_l${L}_val.json > runs/joint_l${L}_val.log 2>&1
  BEST=$(python3 -c "
import json; s=json.load(open('runs/joint_l${L}_val.json'))['summary']
fams={}
for k,v in s.items():
    f=k.split(':')[0]
    if f not in fams or v['mean']>s[fams[f]]['mean']: fams[f]=k
print(','.join(fams.values()))")
  python3 fewshot.py $D runs/joint_l${L}_zoo.pt runs/joint_l${L}_F.pt test 40 2 "b0,$BEST" runs/joint_l${L}_test.json > runs/joint_l${L}_test.log 2>&1
  echo "LAMBDA $L DONE" >> runs/joint_progress.log
done
