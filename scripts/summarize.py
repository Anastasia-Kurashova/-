#!/usr/bin/env python3
"""Extract actual PPO metrics and SR from the saved training/inference logs."""
from pathlib import Path
import csv, re, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
RUNS=[('baseline',100,'Без изменений','python3 train.py --exp_name baseline --save_interval 25'),('max_iters_50',50,'Масштаб: 101 → 51 итерация','python3 train.py --exp_name max_iters_50 --num_envs 64 --max_iters 51'),('box_target_strong',100,'env_cfg.reward_config.scales.box_target = 40.0','python3 train.py --exp_name box_target_strong --num_envs 64 --max_iters 101 --reward_key box_target --reward_value 40'),('qpos_strong',100,'env_cfg.reward_config.scales.robot_target_qpos = 30.0','python3 train.py --exp_name qpos_strong --num_envs 64 --max_iters 101 --reward_key robot_target_qpos --reward_value 30'),('lr_3e_4',100,'cfg_dict["algorithm"]["learning_rate"] = 0.0003','python3 train.py --exp_name lr_3e_4 --num_envs 64 --max_iters 101 --learning_rate 0.0003')]

def parse_train(path):
    if not path.exists(): return {}
    t=path.read_text(errors='replace'); out={}
    for match in re.finditer(r'Learning iteration\s+(\d+)/\d+(.*?)(?=Learning iteration|\Z)',t,re.S):
        i=int(match[1]); b=match[2]; reward=re.search(r'Mean reward:\s*([-\d.]+)',b); sec=re.search(r'Iteration time:\s*([\d.]+)s',b)
        if sec: out[i]={'reward':float(reward[1]) if reward else None,'seconds':float(sec[1])}
    return out

def parse_eval(path):
    if not path.exists(): return None
    t=path.read_text(errors='replace'); m=re.search(r'захватов\s+(\d+)/(\d+),\s*success rate = (\d+)/(\d+),\s*средняя награда\s*([-\d.]+)',t)
    if not m:return None
    return {'grasps':int(m[1]),'episodes':int(m[2]),'successes':int(m[3]),'eval_reward':float(m[5]),'distances':[float(x) for x in re.findall(r'distance=([\d.]+) m',t)]}

rows=[]; fig,(ax,ax2)=plt.subplots(2,1,figsize=(10,8))
for name,i,change,cmd in RUNS:
    folder=ROOT/'logs'/name; data=parse_train(folder/'train.log'); result=parse_eval(folder/'inference.log'); chosen=data.get(i,{}); series=[(k,v['reward']) for k,v in sorted(data.items()) if k<=i and v['reward'] is not None]
    if series:
        ax.plot(*zip(*series),label=name)
        if name != 'qpos_strong':ax2.plot(*zip(*series),label=name)
    row={'experiment':name,'iterations':i+1,'change':change,'command':cmd,'checkpoint':str(folder.relative_to(ROOT)/f'model_{i}.pt'),'mean_reward':chosen.get('reward'),'seconds':round(sum(v['seconds'] for k,v in data.items() if k<=i),2) if i in data else None,'sr':f"{result['successes']}/{result['episodes']}" if result else None,'grasps':result['grasps'] if result else None,'eval_reward':result['eval_reward'] if result else None,'mean_distance_m':round(sum(result['distances'])/len(result['distances']),4) if result and result['distances'] else None}
    rows.append(row)
ax.set(xlabel='Итерация PPO (индекс с нуля)',ylabel='Mean reward',title='Кривые обучения PandaPickCube');ax.grid(alpha=.25);ax.legend();ax2.set(xlabel='Итерация PPO (индекс с нуля)',ylabel='Mean reward',title='Детализация без qpos_strong (иная шкала награды)');ax2.grid(alpha=.25);ax2.legend();fig.tight_layout(); out=ROOT/'results';out.mkdir(exist_ok=True);fig.savefig(out/'training_curves.png',dpi=180);plt.close(fig)
with (out/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
(out/'comparison.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
print(json.dumps(rows,ensure_ascii=False,indent=2))
