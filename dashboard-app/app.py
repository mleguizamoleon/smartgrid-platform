import os
import dash
from dash import dcc, html
from dash.dependencies import Input, Output
import plotly.graph_objects as go
import pandas as pd
from influxdb_client import InfluxDBClient
import logging
import time
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from pulp import LpProblem, LpMinimize, LpVariable, value

# --- CONFIGURACIÓN ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - [%(levelname)s] - %(message)s')
INFLUXDB_URL = os.getenv('INFLUXDB_URL', 'http://influxdb:8086')
INFLUXDB_TOKEN = os.getenv('INFLUXDB_TOKEN', 'SuperSecureToken')
INFLUXDB_ORG = 'SmartGridOrg'
INFLUXDB_BUCKET = 'smartgrid_bucket'
MODEL_API_URL = os.getenv('MODEL_API_URL', 'http://model-api:8000')

# --- LÓGICA DE OPTIMIZACIÓN (DESPACHO ECONÓMICO) ---
RESOURCES = {
    'Renovable': {'cost_per_mwh': 20, 'max_mw': 8000},
    'Termica':   {'cost_per_mwh': 70, 'max_mw': 15000}}

def requests_retry_session(
    retries=3,
    backoff_factor=0.3,
    status_forcelist=(500, 502, 504),
    session=None,
):
    session = session or requests.Session()
    retry = Retry(
        total=retries,
        read=retries,
        connect=retries,
        backoff_factor=backoff_factor,
        status_forcelist=status_forcelist,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount('http://', adapter)
    session.mount('https://', adapter)
    return session

def solve_optimization_problem(demand_forecast_kw: list) -> pd.DataFrame:
    """Resuelve el problema de despacho económico usando Programación Lineal con PuLP."""
    demand_forecast_mw = [kw / 1000.0 for kw in demand_forecast_kw]
    time_horizon = len(demand_forecast_mw)
    
    prob = LpProblem("Despacho_Economico", LpMinimize)
    gen_vars = LpVariable.dicts("Generacion", ((t, r) for t in range(time_horizon) for r in RESOURCES.keys()), lowBound=0, cat='Continuous')
    
    prob += sum(RESOURCES[r]['cost_per_mwh'] * gen_vars[(t, r)] for t in range(time_horizon) for r in RESOURCES.keys()), "Costo_Total"
    
    for t in range(time_horizon):
        prob += sum(gen_vars[(t, r)] for r in RESOURCES.keys()) >= demand_forecast_mw[t], f"Cubrir_Demanda_H{t}"
        for r in RESOURCES.keys():
            prob += gen_vars[(t, r)] <= RESOURCES[r]['max_mw'], f"Max_Capacidad_{r}_H{t}"
            
    prob.solve()
    
    if prob.status == 1: # 'Optimal'
        # CORRECCIÓN: La variable 'schedule' no estaba inicializada. Debe ser una lista.
        schedule = []
        for t in range(time_horizon):
            dispatch = {r: value(gen_vars[(t, r)]) for r in RESOURCES.keys()}
            schedule.append({
                'Demanda_Predicha_MW': demand_forecast_mw[t],
                **{f"Gen_{r}_MW": disp_val for r, disp_val in dispatch.items()}
            })
        return pd.DataFrame(schedule)
        
    return pd.DataFrame()

# --- FUNCIONES DE OBTENCIÓN DE DATOS ---
def get_influx_client():
    """Establece conexión con InfluxDB con reintentos para mayor robustez."""
    retries = 5
    for i in range(retries):
        try:
            client = InfluxDBClient(url=INFLUXDB_URL, token=INFLUXDB_TOKEN, org=INFLUXDB_ORG)
            if client.health().status == "pass":
                logging.info("✅ Conexión a InfluxDB establecida para el Dashboard.")
                return client
        except Exception as e:
            logging.error(f"❌ Dashboard no puede conectar a InfluxDB: {e}. Reintentando en 10s...")
            time.sleep(10)
    logging.critical("❌ No se pudo establecer conexión con InfluxDB después de varios intentos.")
    return None

def fetch_realtime_data(query_api, field_name: str, time_range: str = '-1h') -> pd.DataFrame:
    """Consulta datos de series de tiempo desde InfluxDB para los gráficos en tiempo real."""
    if not query_api: return pd.DataFrame()
    
    query = f'''
    from(bucket: "{INFLUXDB_BUCKET}")
    |> range(start: {time_range})
    |> filter(fn: (r) => r["_measurement"] == "telemetry" and r["_field"] == "{field_name}")
    |> yield(name: "mean")
    '''
    try:
        tables = query_api.query(query=query)
        data = [{'time': record.get_time(), 'value': record.get_value()} for table in tables for record in table.records]
        df = pd.DataFrame(data)
        if not df.empty:
            df['time'] = pd.to_datetime(df['time'])
            df = df.set_index('time')
        return df
    except Exception as e:
        logging.error(f"Error al consultar InfluxDB para {field_name}: {e}")
        return pd.DataFrame()

def fetch_forecast_and_optimize() -> pd.DataFrame:
    """Solicita el pronóstico a la model-api y ejecuta la optimización."""
    try:
        logging.info("Solicitando pronóstico de 24h a la Model API...")
        session = requests_retry_session()
        response = session.post(f"{MODEL_API_URL}/predict_forecast", timeout=30)
        response.raise_for_status()
        forecast_json = response.json()
        
        df_forecast = pd.DataFrame(forecast_json)
        df_forecast['timestamp'] = pd.to_datetime(df_forecast['timestamp'])
        df_forecast.set_index('timestamp', inplace=True)
        
        demand_kw = df_forecast['predicted_load'].tolist()
        df_dispatch = solve_optimization_problem(demand_kw)
        
        if not df_dispatch.empty:
            df_dispatch.index = df_forecast.index
            logging.info("✅ Pronóstico y plan de optimización generados exitosamente.")
            return df_dispatch
        else:
            logging.warning("La optimización no encontró una solución.")
    except requests.exceptions.RequestException as e:
        logging.error(f"Error al conectar con la Model API: {e}")
    except Exception as e:
        logging.error(f"Error al procesar los datos del pronóstico y optimización: {e}")
    
    return pd.DataFrame()

# --- INICIALIZACIÓN DE LA APP Y CLIENTES ---
external_stylesheets = ['https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/css/bootstrap.min.css']
app = dash.Dash(__name__, external_stylesheets=external_stylesheets)
server = app.server
influx_client = get_influx_client()
query_api = influx_client.query_api() if influx_client else None

# --- ESTRUCTURA DEL DASHBOARD ---
# CORRECCIÓN: La estructura de `app.layout` era sintácticamente incorrecta.
# Se reescribió para seguir la estructura jerárquica de componentes de Dash.
app.layout = html.Div(style={'backgroundColor': '#f0f2f5'}, children=[
    html.Div(
        className='container-fluid text-white text-center',
        style={'backgroundColor': '#007bff', 'padding': '20px', 'marginBottom': '20px'},
        children=[
            html.H1("SmartGrid Operations Dashboard")
        ]
    ),
    dcc.Interval(id='interval-realtime', interval=15 * 1000, n_intervals=0),
    dcc.Interval(id='interval-proactive', interval=60 * 60 * 1000, n_intervals=0),
    html.Div(className="container", style={'padding': '0 20px'}, children=[
        html.H2("Monitoreo en Tiempo Real (Última Hora)"),
        html.Div(className='row', children=[
            html.Div(className='col-md-6', children=[dcc.Graph(id='live-graph-demand')]),
            html.Div(className='col-md-6', children=[dcc.Graph(id='live-graph-price')])
        ]),
        html.H2("Análisis Proactivo (Próximas 24 Horas)", style={'marginTop': '40px'}),
        html.Div(className='row', children=[
            html.Div(className='col-12', children=[dcc.Graph(id='proactive-graph')])
        ])
    ])
])

# --- LÓGICA INTERACTIVA (CALLBACKS) ---
def create_empty_figure(title, error_message):
    """Crea una figura de Plotly con un mensaje de error centrado."""
    layout = {
        "title": title,
        "xaxis": {"visible": False},
        "yaxis": {"visible": False},
        "annotations": [{
            'text': error_message, 'xref': 'paper', 'yref': 'paper', 
            'showarrow': False, 'font': {'size': 16}
        }]
    }
    return go.Figure(layout=layout)

@app.callback(Output('live-graph-demand', 'figure'), [Input('interval-realtime', 'n_intervals')])
def update_demand_graph(n):
    if not query_api:
        return create_empty_figure('Demanda Nacional en Tiempo Real (SIN)', 'Error: No se pudo conectar a InfluxDB.')
    
    df = fetch_realtime_data(query_api, 'DemandaSIN')
    
    if df.empty:
        return create_empty_figure('Demanda Nacional en Tiempo Real (SIN)', 'No se encontraron datos recientes.')
    
    # CORRECCIÓN: La creación de la figura `go.Figure` era sintácticamente incorrecta.
    fig = go.Figure(data=[go.Scatter(x=df.index, y=df['value'], mode='lines+markers', name='Demanda (kW)')])
    fig.update_layout(title='Demanda Nacional en Tiempo Real (SIN)', xaxis_title='Tiempo', yaxis_title='Potencia (kW)', margin=dict(l=40, r=20, t=40, b=30))
    return fig

@app.callback(Output('live-graph-price', 'figure'), [Input('interval-realtime', 'n_intervals')])
def update_price_graph(n):
    if not query_api:
        return create_empty_figure('Precio de Bolsa Nacional en Tiempo Real', 'Error: No se pudo conectar a InfluxDB.')
    
    df = fetch_realtime_data(query_api, 'PrecioBolsa')
    
    if df.empty:
        return create_empty_figure('Precio de Bolsa Nacional en Tiempo Real', 'No se encontraron datos recientes.')
    
    # CORRECCIÓN: La creación de la figura `go.Figure` era sintácticamente incorrecta.
    fig = go.Figure(data=[go.Scatter(x=df.index, y=df['value'], mode='lines', name='Precio (COP/kWh)', line={'color': 'green'})])
    fig.update_layout(title='Precio de Bolsa Nacional en Tiempo Real', xaxis_title='Tiempo', yaxis_title='Precio (COP/kWh)', margin=dict(l=40, r=20, t=40, b=30))
    return fig

@app.callback(Output('proactive-graph', 'figure'), [Input('interval-proactive', 'n_intervals')])
def update_optimization_graph(n):
    df_plan = fetch_forecast_and_optimize()
    
    title = 'Plan de Despacho de Energía Optimizado vs. Demanda Pronosticada'
    if df_plan.empty:
        return create_empty_figure(title, 'Esperando datos del pronóstico desde la Model API...')

    fig = go.Figure()
    gen_cols = [col for col in df_plan.columns if 'Gen_' in col]
    for col in gen_cols:
        source_name = col.replace('Gen_', '').replace('_MW', '')
        fig.add_trace(go.Bar(x=df_plan.index, y=df_plan[col], name=source_name))
    
    # CORRECCIÓN: El parámetro 'y' pasaba el DataFrame completo en lugar de la columna correcta.
    fig.add_trace(go.Scatter(
        x=df_plan.index, 
        y=df_plan['Demanda_Predicha_MW'], 
        name='Demanda Pronosticada', 
        mode='lines+markers',
        line=dict(color='red', width=3, dash='dash')
    ))
    
    fig.update_layout(
        barmode='stack',
        title=title,
        xaxis_title='Tiempo (Próximas 24 Horas)',
        yaxis_title='Generación / Demanda (MW)',
        margin=dict(l=40, r=20, t=40, b=30),
        legend_title_text='Fuente de Energía'
    )
    return fig

if __name__ == '__main__':
    app.run_server(debug=False, host='0.0.0.0', port=8050)
