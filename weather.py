"""CMSE881: 30-feature XGBoost weather dashboard. Run: streamlit run weather.py"""
from pathlib import Path
from html import escape
import math
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / 'rain_xgboost_30.json'
RAW_NAMES = {
    'HUM': 'UMIDADE RELATIVA DO AR, HORARIA (%)',
    'TEMP': 'TEMPERATURA DO AR - BULBO SECO, HORARIA (°C)',
    'DEW': 'TEMPERATURA DO PONTO DE ORVALHO (°C)',
    'PRES': 'PRESSAO ATMOSFERICA AO NIVEL DA ESTACAO, HORARIA (mB)',
    'RAD': 'RADIACAO GLOBAL (Kj/m²)',
    'GUST': 'VENTO, RAJADA MAXIMA (m/s)',
    'WSPD': 'VENTO, VELOCIDADE HORARIA (m/s)',
}
FEATURES = list(RAW_NAMES) + ['hour','latitude','longitude','height',
    'wdir_sin','wdir_cos','month','dewpoint_gap','pres_change_3h','hum_change_1h','temp_change_1h',
    'rain_lag1','rain_last3h','precip_lag1','pres_change_1h','pres_change_12h','temp_change_3h',
    'hum_change_3h','rad_change_1h','wind_u','wind_v','gust_minus_speed','spec_humidity']
TRAIN_FEATURES = [RAW_NAMES.get(c,c) for c in FEATURES]
assert len(FEATURES) == 30
API_FIELDS = {'HUM':'relative_humidity_2m','TEMP':'temperature_2m','DEW':'dew_point_2m',
    'PRES':'surface_pressure','RAD':'shortwave_radiation','GUST':'wind_gusts_10m',
    'WSPD':'wind_speed_10m','WDIR':'wind_direction_10m','precip':'precipitation'}
BOUNDS = {'precip':(0,150),'PRES':(700,1060),'RAD':(0,5000),'TEMP':(-10,50),
          'DEW':(-30,40),'HUM':(1,100),'WDIR':(0,360),'GUST':(0,60),'WSPD':(0,50)}


def get_json(url, params):
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    data = response.json()
    if data.get('error'):
        raise ValueError(data.get('reason', 'Weather service error'))
    return data


def get_field(obj, *names, default=None):
    for name in names:
        value = obj.get(name) if isinstance(obj, dict) else getattr(obj,name,None)
        if value is not None and value != '':
            return value
    return default


def geo_name(obj):
    return get_field(obj,'name','name_en',default='Unknown')


def geo_code(obj, state=False):
    names = ('isoCode','iso_code','iso2','code','stateCode','state_code') if state else ('isoCode','iso_code','iso2','code','countryCode','country_code','iso3')
    return get_field(obj,*names)


def coordinates(obj):
    try:
        lat, lon = float(get_field(obj,'latitude','lat')), float(get_field(obj,'longitude','lon','lng'))
        if -90 <= lat <= 90 and -180 <= lon <= 180:
            return lat,lon
    except (ValueError,TypeError):
        pass
    return None


def geocode(city, country_code):
    params={'name':city,'count':50,'language':'en','format':'json'}
    if country_code and len(country_code)==2:
        params['countryCode']=country_code
    return get_json('https://geocoding-api.open-meteo.com/v1/search',params).get('results',[])


def get_weather(lat,lon):
    return get_json('https://api.open-meteo.com/v1/forecast', {
        'latitude':lat,'longitude':lon,'hourly':','.join(API_FIELDS.values()),
        'past_days':2,'forecast_days':1,'timezone':'auto','timeformat':'unixtime',
        'wind_speed_unit':'ms','precipitation_unit':'mm','temperature_unit':'celsius'})


def process_weather(data, now=None):
    """Build exact model schema from hourly model estimates at/before now only."""
    now = pd.Timestamp.now(tz='UTC') if now is None else pd.Timestamp(now)
    if now.tzinfo is None:
        raise ValueError('now must include a timezone')
    now = now.tz_convert('UTC')
    h = data['hourly']
    index = pd.to_datetime(h['time'],unit='s',utc=True)
    df = pd.DataFrame({k:pd.to_numeric(h[v],errors='coerce') if v in h else np.full(len(index),np.nan)
                       for k,v in API_FIELDS.items()}, index=index).sort_index()
    df = df[~df.index.duplicated(keep='last')].loc[:now.floor('h')]
    if df.empty:
        raise ValueError('No current or past hourly data available.')
    stamp = df.index[-1]
    if now-stamp > pd.Timedelta(hours=2):
        raise ValueError('Latest hourly weather data is more than two hours old.')
    # Exact UTC hourly grid prevents DST or missing timestamps from shifting lags.
    df = df.reindex(pd.date_range(stamp-pd.Timedelta(hours=47),stamp,freq='h'))
    df['RAD'] *= 3.6 # mean W/m² over preceding hour -> kJ/m²
    df.loc[df['RAD'].between(-50,0,inclusive='left'),'RAD']=0
    for c,(lo,hi) in BOUNDS.items():
        df[c] = df[c].where(df[c].between(lo,hi))
    df.loc[df['DEW']>df['TEMP']+1,'DEW']=np.nan
    # Detect stuck sequences using only available past values. Preserve valid 100% RH.
    for c in ['TEMP','DEW','PRES','HUM']:
        s=df[c]; runs=s.ne(s.shift()).cumsum(); bad=s.notna() & (s.groupby(runs).transform('size')>=24)
        if c=='HUM': bad &= s<100
        df.loc[bad,c]=np.nan
    # No future-based interpolation. XGBoost handles remaining NaN natively.
    df['hour']=df.index.hour; df['month']=df.index.month
    for c,key in [('latitude','latitude'),('longitude','longitude'),('height','elevation')]:
        df[c]=pd.to_numeric(data.get(key),errors='coerce')
    theta=np.deg2rad(df['WDIR'])
    df['wdir_sin']=np.sin(theta); df['wdir_cos']=np.cos(theta)
    df['dewpoint_gap']=df['TEMP']-df['DEW']
    for col,short,hours in [('PRES','pres',[1,3,12]),('HUM','hum',[1,3]),('TEMP','temp',[1,3]),('RAD','rad',[1])]:
        for n in hours: df[f'{short}_change_{n}h']=df[col]-df[col].shift(n)
    rain=(df['precip']>0.1).astype(float).where(df['precip'].notna())
    df['rain_lag1']=rain.shift(1); df['rain_last3h']=rain.shift(1)+rain.shift(2)+rain.shift(3)
    df['precip_lag1']=df['precip'].shift(1)
    df['wind_u']=df['WSPD']*df['wdir_sin']; df['wind_v']=df['WSPD']*df['wdir_cos']
    df['gust_minus_speed']=df['GUST']-df['WSPD']
    e=6.112*np.exp(17.67*df['DEW']/(df['DEW']+243.5))
    df['spec_humidity']=1000*0.622*e/(df['PRES']-0.378*e)
    frame=df[FEATURES].iloc[[-1]].replace([np.inf,-np.inf],np.nan).astype('float32').reset_index(drop=True)
    timezone=data.get('timezone')
    if not timezone: raise ValueError('Weather API did not return the location time zone.')
    local=stamp.tz_convert(timezone)
    frame.insert(0,'datetime',local.strftime('%Y-%m-%d %H:%M:%S %Z (%z)'))
    return frame,timezone,stamp


def model_input(frame):
    return frame[FEATURES].rename(columns=RAW_NAMES).loc[:,TRAIN_FEATURES]


def read_model(path):
    from xgboost import XGBClassifier
    model=XGBClassifier()
    model.load_model(str(path))
    if model.get_booster().feature_names != TRAIN_FEATURES or model.get_booster().num_features()!=30:
        raise ValueError('Model feature names/order do not match CSE881.ipynb. Export its xgb_m model.')
    return model


def main():
    import streamlit as st
    from country_state_city import Country, State, City
    st.set_page_config(page_title='Weather Observatory',page_icon='🌦️',layout='wide')
    st.markdown('''<style>
    .block-container{max-width:1240px;padding-top:2rem;padding-bottom:3rem}
    .wx-hero{background:linear-gradient(115deg,#10243e,#1c4a72 67%,#267c91);border-radius:22px;padding:28px 32px;color:white;margin-bottom:18px}
    .wx-hero h1{color:white;margin:6px 0;font-size:2.3rem;padding:0}.wx-hero p{color:#d9eaf3;margin:0}
    .wx-eye{font-size:.73rem;letter-spacing:.17em;font-weight:700;color:#a8d7e9;text-transform:uppercase}
    .wx-metrics{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:12px 0 18px}
    .wx-metric{border-radius:16px;background:linear-gradient(145deg,#142b45,#1c3d59);padding:17px;color:#f1f8ff;min-width:0}
    .wx-label{font-size:.83rem;color:#b8cfdf}.wx-value{font-size:1.8rem;font-weight:750;margin:6px 0;overflow-wrap:anywhere}
    .wx-rain{border-radius:18px;background:linear-gradient(125deg,#102940,#174d62);padding:24px;color:#f0f8ff}
    .wx-prob{font-size:3rem;font-weight:800;margin:8px 0}.wx-track{height:12px;background:#ffffff25;border-radius:99px;overflow:hidden;margin:12px 0}.wx-fill{height:100%;background:linear-gradient(90deg,#75c8df,#c3f2ff)}
    .stButton>button,.stDownloadButton>button{border-radius:10px;font-weight:650}
    @media(max-width:720px){.wx-metrics{grid-template-columns:repeat(2,minmax(0,1fr))}.wx-hero{padding:20px}}
    </style><div class="wx-hero"><div class="wx-eye">CMSE 881 / Weather observatory</div><h1>🌦️ Weather &amp; Rain Classifier</h1><p>XGBoost · 30 model features · Destination local time · Current-hour classification</p></div>''',unsafe_allow_html=True)
    @st.cache_data
    def countries(): return Country.get_countries()
    @st.cache_data
    def states(code): return State.get_states_of_country(code)
    @st.cache_data
    def cities(cc,sc): return City.get_cities_of_state(cc,sc)
    @st.cache_data(ttl=3600)
    def cached_geocode(city,cc): return geocode(city,cc)
    @st.cache_resource
    def cached_model(path,mtime): return read_model(path)
    def options(seq,state=False):
        return sorted([x for x in seq if geo_code(x,state) and geo_name(x)!='Unknown'],key=geo_name)
    def default(seq,name): return next((i for i,x in enumerate(seq) if geo_name(x).casefold()==name.casefold()),0)
    with st.sidebar:
        st.header('🌍 Explore a location')
        cs=options(countries())
        if not cs: st.error('No countries available.'); st.stop()
        country=st.selectbox('Country',cs,index=default(cs,'Brazil'),format_func=geo_name)
        cc=str(geo_code(country)); cn=geo_name(country)
        ss=options(states(cc),True)
        state=st.selectbox('State / Province',ss,index=default(ss,'Rio de Janeiro'),format_func=geo_name,key=f'state_{cc}') if ss else None
        sn=geo_name(state) if state else ''; sc=str(geo_code(state,True)) if state else ''
        ct=sorted(cities(cc,sc),key=geo_name) if sc else []
        manual=st.checkbox('Search city manually',value=not bool(ct))
        city=None; coords=None
        if not manual and ct:
            city=st.selectbox('City',ct,index=default(ct,'Rio de Janeiro'),format_func=geo_name,key=f'city_{cc}_{sc}')
            city_name=geo_name(city); coords=coordinates(city)
        else:
            city_name=st.text_input('City name',value='Rio de Janeiro' if cc=='BR' else '')
        if not coords and city_name.strip():
            try:
                matches=cached_geocode(city_name.strip(),cc)
                if sn and not manual:
                    matches=[m for m in matches if str(m.get('admin1','')).casefold()==sn.casefold()]
                if matches:
                    match=st.selectbox('Confirm location',matches,format_func=lambda m:', '.join(str(m.get(k)) for k in ['name','admin1','country'] if m.get(k)))
                    coords=coordinates(match); city_name=match['name']; sn=match.get('admin1','')
                else: st.warning('No matching location. Try manual search or another spelling.')
            except (requests.RequestException,ValueError) as exc: st.error(f'Location lookup failed: {exc}')
        location=', '.join(x for x in [city_name,sn,cn] if x)
        fetch=st.button('Get weather & classify rain',type='primary',use_container_width=True,disabled=not bool(coords))
        st.divider(); st.subheader('Model status')
        if MODEL_PATH.is_file(): st.success('XGBoost model file found')
        else: st.info('Train or export rain_xgboost_30.json first. Weather lookup still works.')
        st.caption('Display: city local time • model hour/month: UTC • no API key')
    st.subheader('📍 '+location)
    if fetch:
        st.session_state.pop('wx30_result',None)
        try:
            with st.spinner('Retrieving hourly weather and constructing 30 features…'):
                data=get_weather(*coords)
                frame,tz,stamp=process_weather(data)
                st.session_state['wx30_result']=(frame,tz,stamp,location,cc)
        except (requests.RequestException,ValueError,KeyError,TypeError) as exc:
            st.error(f'Weather request or processing failed: {exc}')
    if 'wx30_result' not in st.session_state:
        st.info('Select a city and click Get weather & classify rain.')
        return
    frame,tz,stamp,shown,shown_cc=st.session_state['wx30_result']
    if shown!=location: st.warning(f'Showing previous results for {shown}. Fetch again for the selected city.')
    st.caption(f'{shown} · Local time: {frame.at[0,"datetime"]} · {tz}')
    def fmt(c,n=1):
        v=frame.at[0,c]; return f'{v:,.{n}f}' if pd.notna(v) else 'N/A'
    cards=[('🌡️ Temperature','TEMP','°C'),('💧 Humidity','HUM','%'),('🌬️ Wind speed','WSPD','m/s'),('◉ Surface pressure','PRES','hPa')]
    st.markdown('<div class="wx-metrics">'+''.join(f'<div class="wx-metric"><div class="wx-label">{label}</div><div class="wx-value">{fmt(c)}</div><div class="wx-label">{unit}</div></div>' for label,c,unit in cards)+'</div>',unsafe_allow_html=True)
    left,right=st.columns([1.35,1])
    missing=frame[FEATURES].columns[frame[FEATURES].isna().iloc[0]].tolist()
    with left:
        st.subheader('XGBoost rain classification')
        if shown_cc.upper()!='BR': st.warning('Trained on Brazilian stations; accuracy outside Brazil is unvalidated.')
        if not MODEL_PATH.is_file(): st.info('Run python train_xgboost_30.py or export xgb_m from CSE881.ipynb.')
        elif frame[list(RAW_NAMES)].isna().all(axis=1).iloc[0]: st.warning('Insufficient atmospheric inputs.')
        else:
            try:
                model=cached_model(str(MODEL_PATH),MODEL_PATH.stat().st_mtime_ns)
                p=float(model.predict_proba(model_input(frame))[0,1])
                if not math.isfinite(p) or not 0<=p<=1: raise ValueError('Invalid model output')
                st.markdown(f'<div class="wx-rain"><div class="wx-eye">Estimated rain probability</div><div class="wx-prob">{p:.1%}</div><div class="wx-track"><div class="wx-fill" style="width:{p*100:.3f}%"></div></div>Current hour · precipitation &gt; 0.1 mm</div>',unsafe_allow_html=True)
                st.caption('Same-hour classification, not a next-hour forecast. The API provides numerical weather estimates, not station measurements; live probabilities are not validated.')
            except Exception as exc: st.error(f'Model prediction failed: {exc}')
    with right:
        st.subheader('Input quality')
        st.metric('Available features',f'{30-len(missing)} / 30'); st.progress((30-len(missing))/30)
        if missing: st.warning('Missing: '+', '.join(missing))
        else: st.success('All 30 features available')
        st.caption(f'UTC model hour: {fmt("hour",0)} · UTC month: {fmt("month",0)}')
        st.caption(f'Grid latitude {fmt("latitude",3)} · longitude {fmt("longitude",3)} · elevation {fmt("height")} m')
    st.divider(); st.subheader('30 model features + local datetime')
    st.dataframe(frame,use_container_width=True,hide_index=True)
    st.download_button('Download CSV',frame.to_csv(index=False).encode('utf-8-sig'),'weather_xgboost_30.csv','text/csv',use_container_width=True)
    with st.expander('Exact training feature names and order'):
        st.dataframe(pd.DataFrame({'UI feature':FEATURES,'Training feature':TRAIN_FEATURES}),hide_index=True,use_container_width=True)
    st.caption('Weather data: Open-Meteo · Hourly numerical estimates · Model: CSE881 Brazilian station dataset')

if __name__=='__main__':
    main()
