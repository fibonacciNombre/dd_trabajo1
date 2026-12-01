"""Pronóstico directo a 14 días y escenarios de demanda durante la reposición."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import expit, ndtri
from xgboost import XGBRegressor

HORIZON = 14
WINDOW = 14
MODELS = ['XGBoost', 'LSTM', 'Semanal', 'Media4']

def read_group(path):
    """Filtra los SKU del Grupo 4, elimina filas idénticas y devuelve el calendario diario de ventas y los conteos de limpieza."""
    groups = pd.read_excel(path, sheet_name='Hoja1', header=None, dtype=str)
    codes = groups.loc[groups[1].str.strip().eq('GRUPO 4'), 0].tolist()
    raw = pd.read_excel(path, sheet_name='Data', skiprows=1, dtype={'Código':str})
    raw = raw[raw['Código'].isin(codes)].copy()
    before = len(raw)
    raw = raw.drop_duplicates()
    daily = raw.groupby(['Días','Código'])['Ventas (cantidad)'].sum(min_count=1).unstack()
    daily = daily.reindex(pd.date_range(daily.index.min(),daily.index.max()),columns=codes)
    return daily, before, before-len(raw)

def causal_fill(series):
    """Completa los huecos usando hasta cuatro valores anteriores del mismo día semanal. Si aún no hay una semana de historia, usa la media previa disponible o cero al inicio."""
    y = series.to_numpy().copy()
    for i in np.flatnonzero(~np.isfinite(y)):
        prior = y[max(0,i-28):i]
        same = y[i-7::-7][:4] if i>=7 else []
        y[i] = np.mean(same) if len(same) else np.mean(prior) if len(prior) else 0.
    return y

def samples(arr, dates, origins, actual=None):
    """Construye una muestra por origen, SKU y horizonte. Devuelve secuencias para LSTM, variables para XGBoost, metadatos, objetivos y dos referencias semanales."""
    seq, tab, meta, targets, base = [],[],[],[],[]
    for origin in origins:
        for j in range(arr.shape[1]):
            past = arr[:origin,j]
            for h in range(HORIZON):
                value = actual[origin+h,j] if actual is not None else 0.
                if not np.isfinite(value): continue
                date = dates[0]+pd.Timedelta(days=origin+h)
                offset = (6-h)%7
                weekly = past[-1-offset::-7][:4]
                look = past[-WINDOW:]
                model_info = [*np.eye(arr.shape[1])[j],np.sin(2*np.pi*date.weekday()/7),np.cos(2*np.pi*date.weekday()/7),h/13]
                seq.append(look)
                meta.append(model_info)
                tab.append([*look,*model_info,weekly.mean(),past[-28:].mean()])
                targets.append(value)
                base.append([weekly[0],weekly.mean()])
    return tuple(np.asarray(v) for v in (seq,tab,meta,targets,base))

class LSTM:
    """Red LSTM de una capa entrenada con retropropagación temporal y Adam."""
    def __init__(self, meta_size):
        """Inicializa las ocho celdas recurrentes y la capa de salida con una semilla fija. meta_size indica cuántas variables acompañan a la secuencia."""
        self.rng = np.random.default_rng(41)
        self.width = 8
        k = self.width
        self.W = self.rng.normal(0,.25,(k+1,4*k))
        self.b = np.zeros(4*k)
        self.b[k:2*k] = 1.
        self.V = self.rng.normal(0,.2,(k+meta_size,1))
        self.a = np.zeros(1)

    def forward(self,x,m):
        """Recorre las ventas en orden temporal, combina el estado final con los metadatos y devuelve la predicción escalada y los estados necesarios para calcular los gradientes."""
        h = np.zeros((len(x),self.width))
        c = np.zeros_like(h)
        cache = []
        for xt in x.T:
            joined = np.column_stack([xt,h])
            u,f,o,g = np.split(joined@self.W+self.b,4,axis=1)
            u,f,o,g = expit(u),expit(f),expit(o),np.tanh(g)
            prev = c
            c = f*c+u*g
            h = o*np.tanh(c)
            cache.append((joined,u,f,o,g,prev,c))
        z = np.column_stack([h,m])
        return (z@self.V+self.a).ravel(),z,cache

    def fit(self,x,m,y):
        """Ajusta los pesos durante 24 épocas por lotes de hasta 128 muestras. Propaga el error hacia atrás en el tiempo y actualiza los parámetros con Adam."""
        self.scale = max(1.,np.std(y))
        pars = [self.W,self.b,self.V,self.a]
        mom = [np.zeros_like(p) for p in pars]
        var = [p.copy() for p in mom]
        step = 0
        for _ in range(24):
            order = self.rng.permutation(len(y))
            for start in range(0,len(y),128):
                idx = order[start:start+128]
                pred,z,cache = self.forward(x[idx]/self.scale,m[idx])
                dy = (2*(pred-y[idx]/self.scale)/len(idx))[:,None]
                dh = (dy@self.V.T)[:,:self.width]
                dc = np.zeros_like(dh)
                dw,db = np.zeros_like(self.W),np.zeros_like(self.b)
                for joined,u,f,o,g,prev,c in reversed(cache):
                    t = np.tanh(c)
                    dc += dh*o*(1-t*t)
                    da = np.column_stack([dc*g*u*(1-u),dc*prev*f*(1-f),dh*t*o*(1-o),dc*u*(1-g*g)])
                    dw += joined.T@da
                    db += da.sum(axis=0)
                    dh = (da@self.W.T)[:,1:]
                    dc = dc*f
                step += 1
                for p,gr,mo,va in zip(pars,[dw,db,z.T@dy,dy.sum(axis=0)],mom,var):
                    mo *= .9
                    mo += .1*gr
                    va *= .999
                    va += .001*gr**2
                    p -= .008*(mo/(1-.9**step))/(np.sqrt(va/(1-.999**step))+1e-8)

    def predict(self,x,m):
        """Aplica la escala usada al entrenar y convierte la salida de la red a unidades de venta."""
        return self.forward(x/self.scale,m)[0]*self.scale

def train(arr,dates,raw,end):
    """Entrena XGBoost y LSTM en bloques históricos de 14 días con objetivos observados anteriores al índice de corte end."""
    # Los bloques de objetivos no se solapan: cada fecha se evalúa una sola vez en el conjunto de entrenamiento.
    seq,tab,meta,y,_ = samples(arr,dates,range(end-HORIZON,27,-HORIZON),raw)
    trees=XGBRegressor(n_estimators=110,max_depth=3,learning_rate=.05,n_jobs=1,random_state=41)
    trees.fit(tab,y)
    net=LSTM(meta.shape[1])
    net.fit(seq,meta,y)
    return trees,net

def predict(models,arr,dates,origin):
    """Pronostica los 14 días desde origin para cada SKU. Devuelve las cuatro columnas en el orden de MODELS y limita los pronósticos a valores no negativos."""
    seq,tab,meta,_,base=samples(arr,dates,[origin])
    tree,net=models
    return np.maximum(0,np.column_stack([tree.predict(tab),net.predict(seq,meta),base]))

def metrics(frame):
    """Calcula WAPE, BIAS, MAE, RMSE y MAPE por método. El error es pronóstico menos venta real; el MAPE usa solo ventas positivas."""
    values={}
    for model in MODELS:
        e=frame[model]-frame.Real
        pos=frame.Real>0
        values[model]=dict(WAPE=100*abs(e).sum()/frame.Real.sum(),BIAS=100*e.sum()/frame.Real.sum(),MAE=abs(e).mean(),RMSE=np.sqrt((e**2).mean()),MAPE=100*(abs(e[pos])/frame.Real[pos]).mean())
    return values

def main():
    """Lee el Excel, valida los modelos en orden temporal y exporta el pronóstico del Grupo 4 y los datos del simulador."""
    # Recibe la ruta del Excel y el directorio de salida desde la línea de comandos.
    parser=argparse.ArgumentParser()
    parser.add_argument('excel')
    parser.add_argument('--salida',default='resultados')
    args=parser.parse_args()
    out=Path(args.salida)
    out.mkdir(exist_ok=True,parents=True)
    # Cada columna representa un SKU y cada fila una fecha del calendario del grupo.
    d,count,dup=read_group(args.excel)
    # Conserva las ventas originales, incluidos los faltantes, para los objetivos y la evaluación.
    raw=d.to_numpy()
    # Completa solo las entradas de los modelos con la historia anterior de cada producto.
    arr=np.column_stack([causal_fill(d[c]) for c in d])
    # Reserva los últimos 84 días para seis ventanas de 14 días y exige al menos 70 días anteriores.
    end=len(d)-84
    if end<70: raise ValueError('Se requieren al menos 154 días de historia.')
    # Ajusta ambos modelos una vez con las ventas anteriores al período de validación.
    trained=train(arr,d.index,raw,end)
    rows=[]
    # Avanza 14 días por ventana. Se actualiza el historial disponible y se conservan los pesos entrenados.
    for origin in range(end,len(d),HORIZON):
        preds=predict(trained,arr,d.index,origin)
        for j,c in enumerate(d):
            for h in range(HORIZON):
                # Registra la última fecha conocida, la fecha prevista, el SKU, el horizonte, la venta real y los cuatro pronósticos.
                rows.append([d.index[origin-1],d.index[origin+h],c,h+1,raw[origin+h,j],*preds[j*HORIZON+h]])
    test=pd.DataFrame(rows,columns=['Origen','Fecha','SKU','Horizonte','Real',*MODELS])
    # Guarda todas las predicciones de validación para que se pueda auditar cada fecha y producto.
    test.to_csv(out/'validacion.csv',index=False)
    # Calcula indicadores solo donde el Excel aporta una venta real con la que comparar.
    observed=test.dropna(subset=['Real'])
    scores=metrics(observed)
    # Selecciona entre XGBoost y LSTM por el menor WAPE del grupo. Los métodos semanales sirven de referencia.
    best=min(MODELS[:2],key=lambda k:scores[k]['WAPE'])
    # Reentrena ambos modelos con toda la historia y pronostica los 14 días posteriores al cierre del Excel.
    preds=predict(train(arr,d.index,raw,len(d)),arr,d.index,len(d))
    future=[]
    data={}
    for j,c in enumerate(d):
        part=observed[observed.SKU==c]
        # Extrae las 14 filas del producto y la columna del modelo seleccionado para el grupo.
        f=preds[j*14:(j+1)*14]
        daily=f[:,MODELS.index(best)]
        for h in range(14):
            future.append([d.index[-1]+pd.Timedelta(days=h+1),c,*f[h]])
        # Guarda residuos de validación (real menos pronóstico) para simular la variabilidad de la demanda del SKU.
        data[c]=dict(forecast=daily.tolist(),residuals=(part.Real-part[best]).tolist(),metrics=metrics(part),n=len(part),missing=int(d[c].isna().sum()),units=int(d[c].sum()))
    # Exporta las predicciones diarias de los cuatro métodos para compararlas por fecha y SKU.
    pd.DataFrame(future,columns=['Fecha','SKU',*MODELS]).to_csv(out/'pronostico.csv',index=False)
    # Reúne las métricas globales, los datos por producto y los conteos de limpieza para el reporte.
    report=dict(best=best,metrics=scores,skus=data,start=str(d.index[0].date()),end=str(d.index[-1].date()),test=str(d.index[end].date()),days=len(d),rows=count,duplicates=dup,n=len(observed))
    (out/'datos.json').write_text(json.dumps(report,ensure_ascii=False),encoding='utf8')
    # Inserta el reporte en la plantilla HTML para que el simulador pueda abrirse sin conexión.
    template=Path(__file__).with_name('plantilla.html')
    (out/'Simulador_Grupo4.html').write_text(template.read_text(encoding='utf8').replace('__DATA__',json.dumps(report)),encoding='utf8')

if __name__=='__main__':
    main()



