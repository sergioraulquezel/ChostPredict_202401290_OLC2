import csv, json
from pathlib import Path
from core import Agent, Config, train, evaluate, summarize

ROOT=Path(__file__).resolve().parent
def save_csv(path,rows):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def chart(path,rows,key,title):
    maximum=max(abs(r[key]) for r in rows) or 1
    bars=''
    for i,r in enumerate(rows):
        y=60+i*65; width=abs(r[key])/maximum*240
        x=410 if r[key]>=0 else 410-width
        bars+=f'<text x="15" y="{y+20}">{r["agent"]}</text><line x1="410" x2="410" y1="{y-5}" y2="{y+35}" stroke="#20382a"/><rect x="{x}" y="{y}" width="{width}" height="30" fill="{"#24875d" if r[key]>=0 else "#a8493f"}"/><text x="665" y="{y+20}">{r[key]:.2f}</text>'
    Path(path).write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="800" height="{100+65*len(rows)}"><rect width="100%" height="100%" fill="#f5f8ef"/><g font-family="Arial" font-size="16"><text x="15" y="30">{title}</text>{bars}</g></svg>',encoding='utf-8')

def run():
    out=ROOT/'reports'; out.mkdir(exist_ok=True); (ROOT/'models').mkdir(exist_ok=True)
    experiments=[]; selected={}
    configs=[Config(),Config(alpha=.2,gamma=.95,decay=.997),Config(alpha=.1,gamma=.99,decay=.998)]
    for algorithm in ('qlearning','sarsa'):
        best=None
        for i,cfg in enumerate(configs):
            print(algorithm,i+1,flush=True)
            agent=Agent(algorithm,cfg); logs=train(agent)
            save_csv(out/f'train_{algorithm}_{i+1}.csv',logs)
            # Curva por bloques de 50 episodios, sin ocultar el registro original.
            blocks=[dict(agent=str(j+1),reward=sum(r['reward'] for r in logs[j:j+50])/len(logs[j:j+50])) for j in range(0,len(logs),50)]
            chart(out/f'learning_{algorithm}_{i+1}.svg',blocks,'reward','Recompensa media por bloque de 50 episodios')
            validation=evaluate({algorithm:agent},100000)
            score=summarize(validation)[0]
            save_csv(out/f'validation_{algorithm}_{i+1}.csv',validation)
            experiments.append(dict(configuration=i+1,**agent.export()['config'],**score))
            (ROOT/'models'/f'{algorithm}_{i+1}.json').write_text(json.dumps(agent.export()),encoding='utf-8')
            if best is None or score['reward']>best[0]: best=(score['reward'],agent,i+1)
        selected[algorithm]=best[1]
        (ROOT/'models'/f'{algorithm}.json').write_text(json.dumps(best[1].export()),encoding='utf-8')
    save_csv(out/'experiments.csv',experiments)
    records=evaluate(selected); summary=summarize(records)
    save_csv(out/'final_episodes.csv',records); save_csv(out/'final_summary.csv',summary)
    for key in ('reward','growth','health','water','survival','optimal_days'): chart(out/f'{key}.svg',summary,key,key)
    (out/'results.json').write_text(json.dumps(dict(experiments=experiments,final=summary),indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))
if __name__=='__main__': run()
