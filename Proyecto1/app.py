"""Servidor local. Iniciar con python app.py; sin servicios externos."""
from pathlib import Path
import io
import json
import threading
import traceback
import uuid
import zipfile
import joblib
from flask import Flask, jsonify, render_template, request, send_from_directory, send_file
from werkzeug.exceptions import HTTPException
from ghostpredict.data import ROOT, DEFAULT_DATA, SCHEMA, Mazes, load_data
from ghostpredict.training import ART, REPORT, train_all, eda, split, predict, write_json

app=Flask(__name__)
app.config['MAX_CONTENT_LENGTH']=80*1024*1024
lock=threading.Lock()
state={'running':False,'message':'Listo para trabajar','error':None,'logs':[]}
dataset=DEFAULT_DATA
cache=None

def log(message):
    with lock:
        state['message']=message; state['logs'].append(message); state['logs']=state['logs'][-80:]

def task(fn):
    with lock:
        if state['running']: raise ValueError('Ya hay una tarea en ejecución. Espere a que termine.')
        state.update(running=True,error=None,logs=[])
    def work():
        try: fn()
        except Exception as exc:
            traceback.print_exc()
            with lock: state['error']=str(exc); state['message']='La tarea no pudo completarse.'
        finally:
            with lock: state['running']=False
    threading.Thread(target=work,daemon=True).start()

def prepare(folder):
    global cache,dataset
    log('Leyendo y validando archivos…')
    df,maze,audit,digest=load_data(folder)
    ti,_,_=split(df); eda(df,maze,ti,audit)
    write_json(REPORT/'auditoria.json',audit)
    cache={'df':df,'maze':maze,'audit':audit,'digest':digest}
    joblib.dump(cache,ART/'cache.pkl',compress=3)
    dataset=Path(folder)
    write_json(ART/'dataset.json',{'path':str(dataset),'digest':digest})
    log(f'{len(df):,} estados integrados. Los originales están preservados.')

@app.get('/')
def home(): return render_template('index.html')

@app.get('/api/status')
def status():
    with lock: out=dict(state); out['logs']=list(state['logs'])
    out['model_ready']=(ART/'model.joblib').is_file()
    out['data_ready']=(REPORT/'eda.json').is_file()
    return jsonify(out)

@app.post('/api/load')
def load():
    task(lambda:prepare(dataset)); return jsonify(ok=True),202

@app.post('/api/upload')
def upload():
    if state['running']: raise ValueError('Espere a que termine la tarea actual.')
    files=request.files.getlist('files')
    if not files or not files[0].filename: raise ValueError('Seleccione el ZIP o los seis archivos del paquete.')
    needed={n+'.csv' for n in SCHEMA}|{'maze_layouts.json'}
    dest=ROOT/'uploads'/uuid.uuid4().hex; dest.mkdir(parents=True)
    received=set()
    if len(files)==1 and files[0].filename.lower().endswith('.zip'):
        with zipfile.ZipFile(files[0].stream) as z:
            if sum(m.file_size for m in z.infolist())>200*1024*1024: raise ValueError('El ZIP descomprimido supera 200 MB.')
            for m in z.infolist():
                name=m.filename.replace('\\','/').split('/')[-1]
                if name in needed:
                    if name in received: raise ValueError('El ZIP repite un archivo requerido: '+name)
                    (dest/name).write_bytes(z.read(m)); received.add(name)
    else:
        for f in files:
            name=f.filename.replace('\\','/').split('/')[-1]
            if name in needed:
                if name in received: raise ValueError('Archivo repetido: '+name)
                f.save(dest/name); received.add(name)
    if received!=needed: raise ValueError('Faltan: '+', '.join(sorted(needed-received)))
    task(lambda:prepare(dest)); return jsonify(ok=True),202

@app.get('/api/data')
def data():
    path=REPORT/'eda.json'
    if not path.is_file(): return jsonify(error='Primero cargue los datos.'),409
    out=json.loads(path.read_text(encoding='utf-8'))
    model=REPORT/'evaluacion.json'
    if model.exists():
        info=json.loads(model.read_text(encoding='utf-8')); current=json.loads((ART/'dataset.json').read_text(encoding='utf-8')) if (ART/'dataset.json').exists() else {}
        out['model_dataset_differs']=bool(current and current['digest']!=info['dataset_sha256'])
    return jsonify(out)

@app.get('/api/maps')
def maps():
    # El editor siempre usa los mapas persistidos del modelo activo.
    if (ART/'model.joblib').exists(): m=joblib.load(ART/'model.joblib')['maze']
    else: m=Mazes(dataset/'maze_layouts.json')
    return jsonify(list(m.maps.values()))

@app.post('/api/train')
def train():
    options=request.get_json(silent=True) or {}; preferred=options.get('modelo','auto')
    if preferred not in ['auto','logistica','arbol','bosque']: raise ValueError('Modelo no reconocido.')
    task(lambda:train_all(dataset,progress=log,preferred=preferred)); return jsonify(ok=True),202

@app.get('/api/evaluation')
def evaluation():
    path=REPORT/'evaluacion.json'
    if not path.exists(): return jsonify(error='Aún no existe un modelo entrenado.'),409
    return jsonify(json.loads(path.read_text(encoding='utf-8')))

@app.post('/api/predict')
def inference():
    path=ART/'model.joblib'
    if not path.exists(): return jsonify(error='Entrene un modelo primero.'),409
    return jsonify(predict(joblib.load(path),request.get_json()))

@app.get('/api/export/<name>')
def export(name):
    allowed=['comparacion.csv','evaluacion.json','configuraciones.json','particiones.csv','predicciones_prueba.csv','limpieza_variables.csv','auditoria.json']
    if name not in allowed: return jsonify(error='Reporte desconocido.'),404
    if not (REPORT/name).exists(): return jsonify(error='El reporte todavía no está disponible.'),404
    return send_from_directory(REPORT,name,as_attachment=True)

@app.get('/api/report.pdf')
def pdf():
    from ghostpredict.reporting import build_pdf
    if not (REPORT/'evaluacion.json').exists(): return jsonify(error='Entrene primero.'),409
    buf=build_pdf(json.loads((REPORT/'evaluacion.json').read_text(encoding='utf-8')))
    return send_file(io.BytesIO(buf),mimetype='application/pdf',as_attachment=True,download_name='GhostPredict_evaluacion.pdf')

@app.errorhandler(Exception)
def error(exc):
    code=exc.code if isinstance(exc,HTTPException) else 400 if isinstance(exc,(ValueError,KeyError,zipfile.BadZipFile)) else 500
    if code==500: traceback.print_exc()
    return jsonify(error=str(exc) if code!=500 else 'Error interno. Revise el registro del servidor.'),code

if (ART/'dataset.json').exists():
    saved=Path(json.loads((ART/'dataset.json').read_text(encoding='utf-8'))['path'])
    if saved.is_dir(): dataset=saved

if __name__=='__main__':
    app.run(host='127.0.0.1',port=5000,debug=False,use_reloader=False)
