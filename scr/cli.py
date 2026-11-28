import argparse
from .experiment import run

def main():
    p=argparse.ArgumentParser(description='Run the offline RL firewall policy simulator.')
    p.add_argument('--episodes',type=int,default=1200); p.add_argument('--eval-episodes',type=int,default=100)
    p.add_argument('--validation-episodes',type=int,default=80); p.add_argument('--steps',type=int,default=100)
    p.add_argument('--seed',type=int,default=7); p.add_argument('--output',default='results')
    a=p.parse_args()
    if min(a.episodes,a.eval_episodes,a.validation_episodes,a.steps)<1: p.error('counts must be positive')
    summary,_=run(a.output,a.episodes,a.eval_episodes,a.steps,a.seed,a.validation_episodes)
    print('\nEvaluation summary (simulation only):')
    for row in summary: print(row)
if __name__=='__main__': main()
