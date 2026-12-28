import json
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
ROOT=Path(__file__).resolve().parent
styles=getSampleStyleSheet()
def pdf(name,title,sections):
    out=ROOT/'docs';out.mkdir(exist_ok=True)
    story=[Paragraph(title,styles['Title']),Spacer(1,18)]
    for heading,paragraphs in sections:
        story.append(Paragraph(escape(heading),styles['Heading2']))
        for text in paragraphs:story.extend([Paragraph(escape(text),styles['BodyText']),Spacer(1,9)])
    SimpleDocTemplate(str(out/name),title=title,topMargin=45,bottomMargin=45).build(story)
def run():
    results=json.loads((ROOT/'reports'/'results.json').read_text(encoding='utf-8'))
    comparison=[f"{r['agent']}: recompensa {r['reward']:.2f}; crecimiento {r['growth']:.2f}; salud {r['health']:.2f}; agua {r['water']:.2f} mm; supervivencia {r['survival']:.1f}%; días óptimos {r['optimal_days']:.2f}." for r in results['final']]
    selection=[]
    for algorithm in ('qlearning','sarsa'):
        rows=[r for r in results['experiments'] if r['agent']==algorithm];best=max(rows,key=lambda r:r['reward'])
        selection.append(f"{algorithm}: configuración seleccionada {best['configuration']} por recompensa de validación {best['reward']:.2f}. " + '; '.join(f"configuración {r['configuration']}: recompensa {r['reward']:.2f}, agua {r['water']:.2f}, crecimiento {r['growth']:.2f}, supervivencia {r['survival']:.1f}%" for r in rows))
    pdf('manual_tecnico.pdf','AgroMind · Manual técnico',[
        ('1. Arquitectura',['core.py encapsula el entorno, los agentes y la evaluación. experiments.py ejecuta el protocolo. Flask expone la interfaz HTML/CSS/JavaScript y una API local. Los entrenamientos de interfaz se ejecutan en un hilo sin pausas artificiales. JSON conserva tablas Q; CSV conserva registros; SVG conserva gráficas.']),
        ('2. Entorno y orden de actualización',['Cada episodio comienza día 1, H=50, S=80, G=0, W=0 y recompensa 0. Hay 90 climas independientes generados con random.Random(semilla).choices(range(4), weights=(45,30,15,10), k=90). Lluvia: 0,0,5,10; evaporación: 8,5,3,2. El agente solo recibe el clima actual.',
        'Acciones 0,1,2,3 corresponden a 0,5,10,15 mm. H nueva = clip(H + I + P - E,0,100). Salud: +3 en 45-75; +1 en 30-44 o 76-85; -3 en 20-29 o 86-95; -6 en 0-19 o 96-100. Se limita la salud a 0-100.',
        'Crecimiento por prioridad: cero si S=0; 2 si H entre 45-75 y S>=70; 1 si H entre 30-85 y S>=40; 0.2 en el resto. W solo acumula riego. Recompensa de humedad: 5,2,-3,-8 para los mismos cuatro rangos. Salud efectiva: +2,0,-2 según mejore, permanezca o empeore. Se resta I/5.',
        'La muerte termina el episodio y añade -30, incluso en día 90. Sobrevivir al día 90 añade 20+0.5G. El bono se aplica una sola vez. No hay estado del día 91.']),
        ('3. Estados y algoritmos',['Tupla (F,Hnivel,C,Snivel), 240 estados y 960 valores Q. F: días 1-30,31-60,61-90. H: 0-29,30-44,45-75,76-85,86-100. S: 1-24,25-49,50-69,70-100. Salud cero es terminal. El entorno conserva valores exactos.',
        'Q-Learning: Q(s,a) += alpha * (r + gamma * max Q(s siguiente) - Q(s,a)). SARSA usa Q(s siguiente,a siguiente), con la misma acción epsilon-greedy ejecutada después. En terminal el objetivo es r. Las tablas comienzan en cero. En entrenamiento se resuelven empates aleatoriamente; evaluación usa epsilon cero y menor código entre máximos.',
        'Baselines: aleatorio uniforme; fijo acción 1; umbral acción 2 si H exacta <45, de lo contrario acción 0. No entrenan. El aleatorio en evaluación usa semilla climática +300000.']),
        ('4. Experimentos y reproducibilidad',['Configuración 1: alpha=0.1, gamma=0.95, epsilon inicial=1, mínimo=0.05, decay=0.995. Configuración 2: alpha=0.2, gamma=0.95, decay=0.997. Configuración 3: alpha=0.1, gamma=0.99, decay=0.998. Las demás variables se conservan. Cada configuración usa 2000 episodios, clima 0-1999 y semilla de agente 42. Epsilon se actualiza al terminar cada episodio con max(mínimo, epsilon*decay).',
        'Validación: 100000-100099. Selección por recompensa media, primer candidato ante empate. Prueba final: 200000-200099 compartidas por los cinco agentes. No se actualizan tablas ni se ajustan parámetros con la prueba.']+selection),
        ('5. Resultados de prueba final',comparison),
        ('6. Interpretación y límites',['Recompensa combina salud, humedad, costo y bono de crecimiento; por ello debe interpretarse junto con agua y supervivencia. El baseline por umbral es competitivo porque usa humedad exacta, mientras los agentes usan intervalos discretos. No se exige superar todos los baselines. La tabla completa permite contrastar consumo y crecimiento sin reducir la decisión a una sola métrica.',
        'La comparación usa una semilla de exploración por configuración; no mide variabilidad entre múltiples entrenamientos. No se demuestra optimalidad global. La representación discreta agrupa estados físicos distintos. Este entorno educativo no representa una recomendación agronómica real.']),
        ('7. Pruebas y salidas',['Nueve pruebas automáticas: tres días del enunciado; límites de humedad/salud; secuencias climáticas; supervivencia y muerte terminal; cambios de fase; actualizaciones 2.87,2.68,-2.2; persistencia y Q congelada en evaluación; reutilización de acción SARSA; endpoints de simulación y exportación.',
        'reports/train_*.csv registra configuración, semillas, epsilon, días, recompensa, crecimiento, salud, agua, supervivencia y días óptimos por episodio. validation_*.csv conserva validaciones. experiments.csv resume selección. final_episodes.csv contiene 500 temporadas; final_summary.csv los cinco promedios. learning_*.svg muestra recompensa media por bloques de 50 episodios. Las seis gráficas restantes comparan métricas de prueba. La traza diaria exportada por la interfaz incluye estado previo, clima, acción, valores actualizados, recompensa diaria, bono y terminal.'])])
    pdf('manual_usuario.pdf','AgroMind · Manual de usuario',[
        ('1. Instalación',['Instala Python 3.11 o posterior. Abre PowerShell en Proyecto2. Ejecuta python -m venv .venv y después .\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt. En este equipo iniciar.bat también reconoce el Python existente en Proyecto1.']),
        ('2. Inicio',['Abre iniciar.bat. Visita http://127.0.0.1:5002 en tu navegador. Mantén la consola abierta; Ctrl+C detiene el servidor. Las dos tablas seleccionadas se cargan al iniciar.']),
        ('3. Entrenar',['Selecciona Q-Learning o SARSA. Ajusta alpha, gamma, epsilon, minimum, decay, episodes y agent_seed. Usa al menos 2000 episodios. Pulsa Entrenar agente y consulta el avance. Al finalizar reemplaza el modelo del algoritmo. No cierres el servidor durante el trabajo.']),
        ('4. Cargar y guardar',['Cargar tabla Q JSON acepta archivos del esquema del proyecto. Los enlaces Guardar permiten descargar las tablas actuales. La carga valida estados, dimensiones y valores finitos. Los modelos cargados manualmente quedan en memoria; descárgalos para conservarlos.']),
        ('5. Simulación',['Elige agente y semilla, pulsa Iniciar / reiniciar. Siguiente día ejecuta una acción automática; Temporada completa ejecuta hasta 90 días o muerte. Consulta clima actual, fase, humedad, salud, crecimiento, agua y recompensa. La parcela cambia de tamaño según crecimiento. Después del final, reinicia para otra temporada. Exportar traza CSV guarda el detalle diario.']),
        ('6. Evaluación y experimentos',['Evaluar políticas actuales compara los cinco agentes en las mismas 100 temporadas sin aprender. La tabla contiene los resultados recién calculados; la gráfica corresponde al experimento original. Los enlaces CSV descargan registros. Para reproducir las seis configuraciones ejecuta python experiments.py; después python make_manuals.py regenera estos manuales.']),
        ('7. Problemas habituales',['Si falta Flask, instala requirements.txt en el Python usado para ejecutar. Si el puerto 5002 está ocupado, cierra otra instancia de AgroMind. Si una tabla es incompatible, utiliza un archivo models/*.json del proyecto. Si el navegador muestra un error, revisa el mensaje rojo y la consola. Para ejecutar las pruebas: python -m unittest discover -s tests -v.'])])
if __name__=='__main__':run()
