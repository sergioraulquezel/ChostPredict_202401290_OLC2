import csv, io, json, random, threading, uuid
from pathlib import Path
from flask import Flask, jsonify, request, render_template, Response, send_from_directory
from core import Environment, Agent, Config, train, choose, evaluate, summarize
from experiments import save_csv

ROOT=Path(__file__).resolve().parent
app=Flask(__name__); app.config['MAX_CONTENT_LENGTH']=2*1024*1024
agents={}; simulations={}; jobs={}; lock=threading.Lock()
for name in ('qlearning','sarsa'):
    path=ROOT/'models'/f'{name}.json'
    if path.exists(): agents[name]=Agent.load(json.loads(path.read_text(encoding='utf-8')))

@app.errorhandler(ValueError)
@app.errorhandler(KeyError)
@app.errorhandler(TypeError)
def invalid(error): return jsonify(error=str(error)),400

@app.get('/')
def home(): return render_template('index.html')
@app.get('/api/status')
def status(): return jsonify(agents=list(agents),jobs=jobs)
@app.post('/api/train')
def training():
    data=request.get_json(); algorithm=data.pop('algorithm'); cfg=Config(**data); cfg.validate(); agent=Agent(algorithm,cfg)
    with lock:
        if any(j['status']=='running' for j in jobs.values()): raise ValueError('Ya hay un entrenamiento activo')
        ident=uuid.uuid4().hex; jobs[ident]=dict(status='running',current=0,total=cfg.episodes)
    def worker():
        try:
            logs=train(agent,lambda current,total:jobs[ident].update(current=current,total=total))
            (ROOT/'models').mkdir(exist_ok=True)
            (ROOT/'models'/f'{algorithm}.json').write_text(json.dumps(agent.export()),encoding='utf-8')
            save_csv(ROOT/'reports'/f'ui_train_{algorithm}.csv',logs)
            agents[algorithm]=agent; jobs[ident]['status']='completed'
        except Exception as e: jobs[ident].update(status='error',error=str(e))
    threading.Thread(target=worker,daemon=True).start(); return jsonify(id=ident)
@app.post('/api/load')
def load():
    agent=Agent.load(request.get_json()); agents[agent.algorithm]=agent
    return jsonify(algorithm=agent.algorithm)
@app.get('/api/model/<name>')
def model(name): return jsonify(agents[name].export())
@app.post('/api/simulation')
def simulation():
    data=request.get_json(); name=data['agent']; seed=int(data.get('seed',200000))
    if name not in (*agents,'random','fixed','threshold'): raise ValueError('Primero carga o entrena el agente')
    ident=uuid.uuid4().hex; simulations[ident]=(Environment(seed),name,random.Random(seed+300000),dict(agents))
    return jsonify(id=ident,**snapshot(simulations[ident][0]))
def snapshot(env):
    return dict(day=env.day,humidity=env.h,health=env.s,growth=env.g,water=env.water,total_reward=env.total,done=env.done,state=None if env.done else env.state(),last=env.trace[-1] if env.trace else None)
@app.post('/api/step/<ident>')
def step(ident):
    env,name,rng,policies=simulations[ident]
    complete=request.get_json().get('complete',False)
    while not env.done:
        env.step(choose(name,env,policies,rng))
        if not complete: break
    return jsonify(snapshot(env))
def csv_response(rows,filename):
    f=io.StringIO(); w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return Response('\ufeff'+f.getvalue(),mimetype='text/csv',headers={'Content-Disposition':f'attachment; filename={filename}'})
@app.get('/api/trace/<ident>')
def trace(ident):
    rows=simulations[ident][0].trace
    if not rows: raise ValueError('Ejecuta al menos un día')
    return csv_response(rows,'traza.csv')
@app.post('/api/evaluate')
def evaluation():
    if not all(k in agents for k in ('qlearning','sarsa')): raise ValueError('Se requieren ambos agentes entrenados')
    records=evaluate(dict(agents)); save_csv(ROOT/'reports'/'ui_evaluation.csv',records)
    return jsonify(summarize(records))
@app.get('/reports/<path:name>')
def report(name): return send_from_directory(ROOT/'reports',name)
if __name__=='__main__':
    print('AgroMind: http://127.0.0.1:5002')
    app.run(host='127.0.0.1',port=5002,debug=False)
