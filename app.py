import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import sqlite3
import json
import io
from scipy.optimize import minimize

# ======================================================
# 🔧 SAYFA AYARLARI
# ======================================================
st.set_page_config(
    page_title="Pazarlama Zeka Platformu (Gelişmiş Sürüm)",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ======================================================
# 🎨 TASARIM: ÖZEL CSS STİLLERİ
# ======================================================
st.markdown("""
<style>
    .stApp { background-color: #0d1117; color: #c9d1d9; }
    h1, h2, h3 { color: #58a6ff; }
    .kpi-card { background: linear-gradient(135deg, #1f2a37, #111827); border-radius: 10px; padding: 25px; border: 1px solid #30363d; box-shadow: 0 4px 15px 0 rgba(0, 0, 0, 0.2); text-align: left; height: 100%; }
    .kpi-card h3 { font-size: 1.1rem; color: #8b949e; margin-bottom: 10px; font-weight: normal; }
    .kpi-card .value { font-size: 2.2rem; font-weight: bold; color: #f0f6fc; }
    .kpi-card .delta { font-size: 1rem; margin-top: 5px; }
    .kpi-card .delta.positive { color: #3fb950; }
    .kpi-card .delta.negative { color: #f85149; }
    .stButton>button { border-radius: 8px; }
</style>
""", unsafe_allow_html=True)

# ======================================================
# VERİ VE MODELLERİN TANIMLANMASI
# ======================================================
DB_FILE = "scenarios_v2.db"
def init_db():
    conn = sqlite3.connect(DB_FILE); cursor = conn.cursor(); cursor.execute("CREATE TABLE IF NOT EXISTS scenarios (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL UNIQUE, inputs_json TEXT NOT NULL, results_json TEXT NOT NULL)"); conn.commit(); conn.close()
def save_scenario_to_db(scenario_data):
    conn = sqlite3.connect(DB_FILE); cursor = conn.cursor(); cursor.execute("INSERT INTO scenarios (name, inputs_json, results_json) VALUES (?, ?, ?)",(scenario_data['name'], json.dumps(scenario_data['inputs']), json.dumps(scenario_data['results']))); conn.commit(); conn.close()
def load_scenarios_from_db():
    conn = sqlite3.connect(DB_FILE); cursor = conn.cursor(); cursor.execute("SELECT name, inputs_json, results_json FROM scenarios"); rows = cursor.fetchall(); conn.close(); scenarios = [];
    for row in rows: scenarios.append({"name": row[0],"inputs": json.loads(row[1]),"results": json.loads(row[2])})
    return scenarios
def delete_all_scenarios_from_db():
    conn = sqlite3.connect(DB_FILE); cursor = conn.cursor(); cursor.execute("DELETE FROM scenarios"); conn.commit(); conn.close()
init_db()

CHANNEL_NAME_MAPPING = {
    'Google Search': 'Google Ads', 'Organik Arama (SEO)': 'SEO', 'Google Ads': 'Google Ads', 'Meta Ads': 'Meta Ads',
    'SEO': 'SEO', 'LinkedIn Ads': 'LinkedIn Ads', 'Webinar': 'Webinar', 'E-posta Bültenleri': 'E-mail',
    'Content Marketing': 'Content Marketing', 'Partner Pazarlaması': 'Partner Pazarlaması', 'Basın Bültenleri': 'Basın Bültenleri'
}

def get_diminished_cvr(base_cvr, base_spend, sim_spend, decay_factor=0.2):
    if base_spend <= 1 or sim_spend <= 1: return base_cvr
    spend_ratio = sim_spend / base_spend
    diminishing_factor = spend_ratio ** (-decay_factor)
    return base_cvr * spend_ratio * diminishing_factor

@st.cache_data
def process_base_data(df):
    df_processed = df.copy()
    safe_div = 1e-6
    df_processed['Temel_CPC'] = df_processed['Harcama'] / (df_processed['Tiklama'] + safe_div)
    df_processed['Temel_CVR'] = df_processed.get('Siparis_Sayisi', 0) / (df_processed['Tiklama'] + safe_div)
    df_processed['Temel_Maliyet_Per_Siparis'] = df_processed['Harcama'] / (df_processed.get('Siparis_Sayisi', 1) + safe_div)
    return df_processed

default_persona_data = {'Kanal': ['Google Ads', 'Google Ads', 'Meta Ads', 'Meta Ads', 'SEO', 'E-mail', 'LinkedIn Ads', 'Webinar'],'Persona': ['Fiyat Odaklı', 'Kalite Arayan', 'Fiyat Odaklı', 'Marka Sadığı', 'Kalite Arayan', 'Marka Sadığı', 'Kurumsal', 'Kurumsal'],'Harcama': [60000, 40000, 50000, 30000, 60000, 70000, 90000, 40000],'Tiklama': [80000, 40000, 70000, 30000, 75000, 50000, 4500, 8000],'Siparis_Sayisi': [2400, 1200, 2500, 1000, 4500, 4000, 500, 200],'Temel_AOV': [150, 250, 140, 180, 280, 200, 450, 600], 'Kampanya': ['%10 İndirim', 'Yeni Ürün Lansmanı', 'Retargeting Kampanyası', 'Retargeting Kampanyası', 'Yeni Ürün Lansmanı', 'Retargeting Kampanyası', 'Yeni Ürün Lansmanı', 'Özel Demo']}
default_persona_df = pd.DataFrame(default_persona_data)
campaign_effects_data = { 'Kampanya': ['%10 İndirim', '%20 İndirim', 'Yeni Ürün Lansmanı', 'Retargeting Kampanyası'], 'Fiyat Odaklı': [1.4, 1.8, 1.0, 1.2], 'Kalite Arayan': [1.1, 1.0, 1.9, 1.1], 'Marka Sadığı': [1.2, 1.3, 1.5, 2.2] }
campaign_cvr_effects_matrix_df = pd.DataFrame(campaign_effects_data).set_index('Kampanya')
campaign_aov_effects_data = { 'Kampanya': ['%10 İndirim', '%20 İndirim', 'Yeni Ürün Lansmanı', 'Retargeting Kampanyası'], 'Fiyat Odaklı': [1.10, 1.20, 1.0, 1.0], 'Kalite Arayan': [1.0, 1.0, 1.5, 1.05], 'Marka Sadığı': [1.05, 1.10, 1.25, 1.1] }
campaign_aov_effects_matrix_df = pd.DataFrame(campaign_aov_effects_data).set_index('Kampanya')
default_channel_aov_effects = {'Google Ads': 1.05, 'Meta Ads': 0.95, 'SEO': 1.10, 'E-mail': 1.05, 'LinkedIn Ads': 1.25, 'Webinar': 1.20}

@st.cache_data
def group_and_aggregate_data(_df, grouping_map):
    df = _df.copy()
    if not grouping_map: df['Kanal Grubu'] = df['Kanal']
    else: df['Kanal Grubu'] = df['Kanal'].map(grouping_map).fillna(df['Kanal'])
    df['__Ciro_Temp__'] = df['Temel_AOV'] * df['Siparis_Sayisi']
    agg_operations = {'Harcama': ('Harcama', 'sum'), 'Tiklama': ('Tiklama', 'sum'), 'Siparis_Sayisi': ('Siparis_Sayisi', 'sum'), '__Ciro_Temp__': ('__Ciro_Temp__', 'sum'), 'Kampanya': ('Kampanya', lambda x: x.mode()[0] if not x.empty else "N/A")}
    grouped_df = df.groupby(['Kanal Grubu', 'Persona']).agg(**agg_operations).reset_index()
    safe_div = 1e-6
    grouped_df['Temel_AOV'] = grouped_df['__Ciro_Temp__'] / (grouped_df['Siparis_Sayisi'] + safe_div)
    grouped_df['Temel_AOV'] = grouped_df['Temel_AOV'].fillna(0)
    grouped_df = grouped_df.drop(columns=['__Ciro_Temp__'])
    grouped_df = grouped_df.rename(columns={'Kanal Grubu': 'Kanal'})
    return grouped_df

def calculate_kpis(df, mode):
    spend_col = "Harcama (₺)" if mode == "Bütçe Odaklı" else "Gereken Harcama (₺)"; revenue_col = "Ciro (₺)" if mode == "Bütçe Odaklı" else "Oluşacak Ciro (₺)"; orders_col = "Tahmini Sipariş" if mode == "Bütçe Odaklı" else "Hedef Sipariş"
    total_spend = df[spend_col].sum(); total_revenue = df[revenue_col].sum(); total_orders = df[orders_col].sum()
    avg_roi = total_revenue / total_spend if total_spend > 0 else 0
    avg_cvr = (df['CVR (%)'] * df[orders_col]).sum() / total_orders if total_orders > 0 else 0
    avg_aov = total_revenue / total_orders if total_orders > 0 else 0
    return {"ciro": total_revenue, "harcama": total_spend, "siparis": total_orders, "roi": avg_roi, "avg_cvr": avg_cvr, "avg_aov": avg_aov}

@st.cache_data
def expand_df_to_all_combos(_df):
    df = _df.copy()
    all_channels = df['Kanal'].unique(); all_personas = df['Persona'].unique()
    all_combos_list = [{'Kanal': ch, 'Persona': p} for ch in all_channels for p in all_personas]
    scaffold_df = pd.DataFrame(all_combos_list)
    merged_df = pd.merge(scaffold_df, df, on=['Kanal', 'Persona'], how='left')
    numeric_cols = merged_df.select_dtypes(include=np.number).columns
    merged_df[numeric_cols] = merged_df[numeric_cols].fillna(0)
    return merged_df

def run_persona_budget_simulation(base_df, campaign_cvr_df, campaign_aov_df, channel_aov_effects, total_budget, selected_campaign, multipliers):
    expanded_df = expand_df_to_all_combos(base_df); safe_div = 1e-6; all_personas_in_data = expanded_df['Persona'].unique()
    expanded_df['Kanal_Carpani'] = expanded_df['Kanal'].map(multipliers).fillna(1.0); expanded_df['Agirlikli_Harcama'] = expanded_df['Harcama'] * expanded_df['Kanal_Carpani']; channel_total_spends = expanded_df.groupby('Kanal')['Agirlikli_Harcama'].sum(); spend_distribution = channel_total_spends / (channel_total_spends.sum() + safe_div); channel_budgets = (spend_distribution * total_budget).to_dict(); expanded_df['Kanal_Bütçesi'] = expanded_df['Kanal'].map(channel_budgets); kanal_toplam_agirlikli_harcama = expanded_df.groupby('Kanal')['Agirlikli_Harcama'].transform('sum'); expanded_df['Sim_Harcama'] = (expanded_df['Agirlikli_Harcama'] / (kanal_toplam_agirlikli_harcama + safe_div)) * expanded_df['Kanal_Bütçesi']; expanded_df['Sim_Tiklama'] = expanded_df['Sim_Harcama'] / (expanded_df['Temel_CPC'] + safe_div)
    if selected_campaign in campaign_cvr_df.index: cvr_multipliers_map = campaign_cvr_df.loc[selected_campaign]
    else: persona_columns = campaign_cvr_df.columns; cvr_multipliers_map = pd.Series([1.0] * len(persona_columns), index=persona_columns)
    cvr_multipliers_map = cvr_multipliers_map.reindex(all_personas_in_data, fill_value=1.0)
    expanded_df['Kampanya_Etkisi_CVR'] = expanded_df['Persona'].map(cvr_multipliers_map)
    expanded_df['Sim_CVR'] = expanded_df.apply(lambda row: get_diminished_cvr(row['Temel_CVR'], row['Harcama'], row['Sim_Harcama'], decay_factor=0.2) * row['Kampanya_Etkisi_CVR'] * row['Kanal_Carpani'], axis=1)
    expanded_df['Sim_Siparis'] = expanded_df['Sim_Tiklama'] * expanded_df['Sim_CVR']
    if selected_campaign in campaign_aov_df.index: aov_multipliers_map = campaign_aov_df.loc[selected_campaign]
    else: persona_columns = campaign_aov_df.columns; aov_multipliers_map = pd.Series([1.0] * len(persona_columns), index=persona_columns)
    aov_multipliers_map = aov_multipliers_map.reindex(all_personas_in_data, fill_value=1.0)
    expanded_df['Kampanya_Etkisi_AOV'] = expanded_df['Persona'].map(aov_multipliers_map)
    expanded_df['Kanal_Etkisi_AOV'] = expanded_df['Kanal'].map(channel_aov_effects).fillna(1.0)
    expanded_df['Sim_AOV'] = expanded_df['Temel_AOV'] * expanded_df['Kampanya_Etkisi_AOV'] * expanded_df['Kanal_Etkisi_AOV']
    expanded_df['Sim_Ciro'] = expanded_df['Sim_Siparis'] * expanded_df['Sim_AOV']; expanded_df['Sim_ROI'] = expanded_df['Sim_Ciro'] / (expanded_df['Sim_Harcama'] + safe_div); expanded_df['Sim_CAC'] = expanded_df['Sim_Harcama'] / (expanded_df['Sim_Siparis'] + safe_div)
    results_df = expanded_df[['Kanal', 'Persona', 'Sim_Harcama', 'Sim_Ciro', 'Sim_ROI', 'Sim_CVR', 'Sim_AOV', 'Sim_Siparis', 'Sim_CAC']].copy(); results_df.rename(columns={'Sim_Harcama': 'Harcama (₺)', 'Sim_Ciro': 'Ciro (₺)', 'Sim_ROI': 'ROI (x)','Sim_CVR': 'CVR (%)', 'Sim_AOV': 'AOV (₺)', 'Sim_Siparis': 'Tahmini Sipariş','Sim_CAC': 'CAC (₺)'}, inplace=True); results_df['CVR (%)'] *= 100; return results_df

def run_persona_goal_simulation(base_df, campaign_cvr_df, campaign_aov_df, channel_aov_effects, target_orders, selected_campaign, multipliers):
    expanded_df = expand_df_to_all_combos(base_df); safe_div = 1e-6; all_personas_in_data = expanded_df['Persona'].unique()
    expanded_df['Kanal_Carpani'] = expanded_df['Kanal'].map(multipliers).fillna(1.0)
    if selected_campaign in campaign_cvr_df.index: cvr_multipliers_map = campaign_cvr_df.loc[selected_campaign]
    else: persona_columns = campaign_cvr_df.columns; cvr_multipliers_map = pd.Series([1.0] * len(persona_columns), index=persona_columns)
    cvr_multipliers_map = cvr_multipliers_map.reindex(all_personas_in_data, fill_value=1.0)
    expanded_df['Kampanya_Etkisi_CVR'] = expanded_df['Persona'].map(cvr_multipliers_map)
    sim_maliyet_per_siparis = expanded_df['Temel_Maliyet_Per_Siparis'] / (expanded_df['Kampanya_Etkisi_CVR'] * expanded_df['Kanal_Carpani'] + safe_div)
    sim_maliyet_per_siparis.replace(0, np.inf, inplace=True)
    channel_efficiency = 1 / (sim_maliyet_per_siparis + safe_div); total_efficiency = channel_efficiency.sum(); order_distribution = channel_efficiency / total_efficiency if total_efficiency > 0 else np.full(len(expanded_df), 1/len(expanded_df)); sim_siparis = order_distribution * target_orders; sim_harcama = sim_siparis * sim_maliyet_per_siparis
    if selected_campaign in campaign_aov_df.index: aov_multipliers_map = campaign_aov_df.loc[selected_campaign]
    else: persona_columns = campaign_aov_df.columns; aov_multipliers_map = pd.Series([1.0] * len(persona_columns), index=persona_columns)
    aov_multipliers_map = aov_multipliers_map.reindex(all_personas_in_data, fill_value=1.0)
    expanded_df['Kampanya_Etkisi_AOV'] = expanded_df['Persona'].map(aov_multipliers_map)
    expanded_df['Kanal_Etkisi_AOV'] = expanded_df['Kanal'].map(channel_aov_effects).fillna(1.0)
    sim_aov = expanded_df['Temel_AOV'] * expanded_df['Kampanya_Etkisi_AOV'] * expanded_df['Kanal_Etkisi_AOV']
    sim_ciro = sim_siparis * sim_aov; sim_cvr = expanded_df['Temel_CVR'] * expanded_df['Kampanya_Etkisi_CVR'] * expanded_df['Kanal_Carpani']; sim_roi = sim_ciro / (sim_harcama + safe_div); sim_cac = sim_harcama / (sim_siparis + safe_div)
    results_df = pd.DataFrame({"Kanal": expanded_df['Kanal'], "Persona": expanded_df['Persona'], "Gereken Harcama (₺)": sim_harcama, "Hedef Sipariş": sim_siparis, "Oluşacak Ciro (₺)": sim_ciro,"ROI (x)": sim_roi, "CVR (%)": sim_cvr * 100, "AOV (₺)": sim_aov,"CAC (₺)": sim_cac}); return results_df

# ======================================================
# 🚀 OPTİMİZASYON CALLBACK FONKSİYONU
# ======================================================
def run_optimization(channels, base_df, budget, campaign, cvr_matrix, aov_matrix, channel_aov):
    """Callback function to run the optimization and update session state."""
    if st.session_state.sim_mode_select != "Bütçe Odaklı":
        st.session_state.optimization_message = ("warning", "Otomatik optimizasyon sadece 'Bütçe Odaklı' modda çalışır.")
        return

    with st.spinner("🤖 En iyi bütçe dağılımı hesaplanıyor, lütfen bekleyin..."):
        def objective_function(weights, base_df, total_budget, campaign, cvr_matrix, aov_matrix, channel_aov):
            multipliers = {ch: w for ch, w in zip(channels, weights)}
            sim_df = run_persona_budget_simulation(base_df, cvr_matrix, aov_matrix, channel_aov, total_budget, campaign, multipliers)
            total_revenue = sim_df['Ciro (₺)'].sum()
            return -total_revenue

        initial_weights = [st.session_state.get(f"slider_{ch}", 1.0) for ch in channels]
        bounds = [(0.5, 2.0)] * len(channels)
        
        result = minimize(
            objective_function, 
            initial_weights, 
            args=(base_df, budget, campaign, cvr_matrix, aov_matrix, channel_aov), 
            method='SLSQP', 
            bounds=bounds
        )
        
        if result.success:
            optimized_weights = result.x
            for i, ch in enumerate(channels):
                st.session_state[f"slider_{ch}"] = optimized_weights[i]
            st.session_state.optimization_message = ("success", "✅ Optimizasyon tamamlandı! En verimli ağırlıklar ayarlandı.")
        else:
            st.session_state.optimization_message = ("error", "❌ Optimizasyon bir çözüm bulamadı. Lütfen ayarlarınızı kontrol edin.")
    
    # st.rerun() komutu buradan kaldırıldı çünkü Streamlit callback sonrası otomatik yeniden çalıştırmayı zaten yapıyor.
    # Bu, 'no-op' uyarısını giderir ve en stabil çalışma şeklidir.

# ======================================================
# 🖥️ STREAMLIT ARAYÜZÜ
# ======================================================
st.title("💡 Pazarlama Zeka Platformu (Gelişmiş Sürüm)")

with st.sidebar:
    st.header("1. Veri Kaynağı")
    data_source_option = st.radio("Veri Seçimi", ("Varsayılan Veri", "Kendi Verimi Yükle"), key="data_source", horizontal=True)
    current_source_id = "default"
    active_data_df = default_persona_df.copy()
    uploaded_file = st.file_uploader("Excel/CSV Yükle", type=['csv', 'xlsx'])
    if data_source_option == "Kendi Verimi Yükle" and uploaded_file:
        current_source_id = uploaded_file.name
        try:
            if uploaded_file.name.endswith('.xlsx'): user_df = pd.read_excel(uploaded_file)
            else: user_df = pd.read_csv(uploaded_file)
            required_columns = ['Kanal', 'Persona', 'Harcama', 'Tiklama', 'Siparis_Sayisi', 'Temel_AOV']
            if 'Kampanya' not in user_df.columns: user_df['Kampanya'] = 'Tanımsız Kampanya'
            if all(col in user_df.columns for col in required_columns):
                st.success("Dosya başarıyla yüklendi ve işlendi.")
                active_data_df = user_df.copy()
                active_data_df['Kanal'] = active_data_df['Kanal'].map(CHANNEL_NAME_MAPPING).fillna(active_data_df['Kanal'])
            else: st.error(f"Gerekli kolonlar bulunamadı: {required_columns}")
        except Exception as e: st.error(f"Dosya okunurken bir hata oluştu: {e}")

# --- AYAR MODELLERİNİ YÖNET ---
if 'cvr_matrix' not in st.session_state: st.session_state.cvr_matrix = campaign_cvr_effects_matrix_df.copy()
if 'aov_matrix' not in st.session_state: st.session_state.aov_matrix = campaign_aov_effects_matrix_df.copy()
if 'channel_aov' not in st.session_state: st.session_state.channel_aov = default_channel_aov_effects.copy()
if 'active_source_id' not in st.session_state or st.session_state.active_source_id != current_source_id:
    st.session_state.active_source_id = current_source_id
    st.session_state.channel_groups = {kanal: kanal for kanal in active_data_df['Kanal'].unique()}
all_original_channels = active_data_df['Kanal'].unique()
for channel in all_original_channels:
    if channel not in st.session_state.channel_groups: st.session_state.channel_groups[channel] = channel
all_current_personas = active_data_df['Persona'].unique()
for persona in all_current_personas:
    if persona not in st.session_state.cvr_matrix.columns: st.session_state.cvr_matrix[persona] = 1.0
    if persona not in st.session_state.aov_matrix.columns: st.session_state.aov_matrix[persona] = 1.0
all_current_campaigns = active_data_df['Kampanya'].unique()
for campaign_name in all_current_campaigns:
    if campaign_name not in st.session_state.cvr_matrix.index and campaign_name != 'N/A': st.session_state.cvr_matrix.loc[campaign_name] = 1.0
    if campaign_name not in st.session_state.aov_matrix.index and campaign_name != 'N/A': st.session_state.aov_matrix.loc[campaign_name] = 1.0

# --- SİMÜLASYON İÇİN VERİYİ HAZIRLA ---
grouped_df = group_and_aggregate_data(active_data_df, st.session_state.channel_groups)
processed_df = process_base_data(grouped_df)

# Slider'lar için başlangıç değerlerini session_state'e ata (eğer yoksa)
CHANNELS = processed_df['Kanal'].unique().tolist()
for ch in CHANNELS:
    if f"slider_{ch}" not in st.session_state:
        st.session_state[f"slider_{ch}"] = 1.0

with st.sidebar:
    st.header("2. Simülasyon Ayarları")
    simulation_mode = st.radio("Simülasyon Modu", ("Bütçe Odaklı", "Hedef Odaklı"), index=0, key="sim_mode_select")
    if simulation_mode == "Bütçe Odaklı":
        total_budget = st.number_input("💰 Toplam Bütçe (₺)", min_value=10000, value=500000, step=10000)
    else:
        target_orders = st.number_input("🎯 Hedeflenen Sipariş Sayısı", min_value=100, value=10000, step=100)
        total_budget = 0 
        
    all_campaigns_in_data = processed_df['Kampanya'].unique().tolist()
    campaign = st.selectbox("Kampanya Tipi", all_campaigns_in_data)
    st.divider()
    st.header("3. Kanal Ağırlıkları (CVR Etkisi)")
    
    # Sabit başlangıç değeri (1.0) kaldırıldı. Değer doğrudan session_state'den alınacak.
    multipliers = {ch: st.slider(ch, 0.5, 2.0, step=0.05, key=f"slider_{ch}") for ch in CHANNELS}
    

# --- ANA EKRAN GÖRÜNÜMÜNÜ YÖNET ---
col1, col2 = st.columns([3, 1])
with col1:
    view = st.radio("Görünüm Seçin:", ["📈 Dashboard", "⚙️ Strateji Ayarları"], horizontal=True, label_visibility="collapsed")

with col2:
    if view == "📈 Dashboard" and simulation_mode == "Bütçe Odaklı":
        st.button(
            "📈 En İyi Dağılımı Bul", 
            on_click=run_optimization,
            args=(
                CHANNELS, 
                processed_df, 
                total_budget, 
                campaign, 
                st.session_state.cvr_matrix, 
                st.session_state.aov_matrix, 
                st.session_state.channel_aov
            ),
            help="Maksimum ciro için en verimli kanal ağırlıklarını bulur.",
            use_container_width=True
        )


if view == "⚙️ Strateji Ayarları":
    st.header("Strateji Parametreleri")
    st.subheader("Kanal Gruplama")
    st.info("Orjinal kanalları daha büyük gruplar altında birleştirmek için 'Kanal Grubu' sütununu düzenleyin.")
    channels_in_current_data = active_data_df['Kanal'].unique()
    current_grouping_dict = {ch: st.session_state.channel_groups.get(ch, ch) for ch in channels_in_current_data}
    grouping_df = pd.DataFrame(current_grouping_dict.items(), columns=['Orjinal Kanal', 'Kanal Grubu']).set_index('Orjinal Kanal')
    edited_grouping_df = st.data_editor(grouping_df, use_container_width=True, key="grouping_editor")
    if edited_grouping_df is not None: st.session_state.channel_groups.update(edited_grouping_df.to_dict()['Kanal Grubu'])
    st.divider()
    grouped_channels = sorted(list(set(st.session_state.channel_groups.values())))
    current_channel_aov = st.session_state.channel_aov.copy()
    st.session_state.channel_aov = {group: current_channel_aov.get(group, 1.0) for group in grouped_channels}
    st.subheader("Kanalların AOV Etki Çarpanları (Grup Bazında)")
    channel_aov_df = pd.DataFrame(st.session_state.channel_aov.items(), columns=['Kanal Grubu', 'AOV Çarpanı']).set_index('Kanal Grubu')
    edited_channel_aov_df = st.data_editor(channel_aov_df, use_container_width=True, key="channel_editor")
    if edited_channel_aov_df is not None: st.session_state.channel_aov = edited_channel_aov_df.to_dict()['AOV Çarpanı']
    st.divider()
    st.subheader("Kampanyaların CVR Etki Çarpanları"); edited_cvr_matrix = st.data_editor(st.session_state.cvr_matrix, use_container_width=True, key="cvr_editor")
    if edited_cvr_matrix is not None: st.session_state.cvr_matrix = edited_cvr_matrix
    st.subheader("Kampanyaların AOV Etki Çarpanları"); edited_aov_matrix = st.data_editor(st.session_state.aov_matrix, use_container_width=True, key="aov_editor")
    if edited_aov_matrix is not None: st.session_state.aov_matrix = edited_aov_matrix
    for col in st.session_state.cvr_matrix.columns: st.session_state.cvr_matrix[col] = pd.to_numeric(st.session_state.cvr_matrix[col], errors='coerce').fillna(1.0)
    for col in st.session_state.aov_matrix.columns: st.session_state.aov_matrix[col] = pd.to_numeric(st.session_state.aov_matrix[col], errors='coerce').fillna(1.0)
    for ch_key, value in st.session_state.channel_aov.items():
        try: st.session_state.channel_aov[ch_key] = float(value)
        except (ValueError, TypeError): st.session_state.channel_aov[ch_key] = 1.0

# --- SİMÜLASYON SONUÇLARINI HESAPLA ---
base_multipliers = {ch: 1.0 for ch in CHANNELS}
if simulation_mode == "Bütçe Odaklı":
    sim_results_df = run_persona_budget_simulation(processed_df, st.session_state.cvr_matrix, st.session_state.aov_matrix, st.session_state.channel_aov, total_budget, campaign, multipliers)
    base_results_df = run_persona_budget_simulation(processed_df, st.session_state.cvr_matrix, st.session_state.aov_matrix, st.session_state.channel_aov, total_budget, campaign, base_multipliers)
else:
    sim_results_df = run_persona_goal_simulation(processed_df, st.session_state.cvr_matrix, st.session_state.aov_matrix, st.session_state.channel_aov, target_orders, campaign, multipliers)
    base_results_df = run_persona_goal_simulation(processed_df, st.session_state.cvr_matrix, st.session_state.aov_matrix, st.session_state.channel_aov, target_orders, campaign, base_multipliers)

sim_kpis = calculate_kpis(sim_results_df, simulation_mode); base_kpis = calculate_kpis(base_results_df, simulation_mode)
ciro_delta = (sim_kpis['ciro'] - base_kpis['ciro']) / base_kpis['ciro'] if base_kpis['ciro'] > 0 else 0
siparis_delta = (sim_kpis['siparis'] - base_kpis['siparis']) / base_kpis['siparis'] if base_kpis['siparis'] > 0 else 0
roi_delta = sim_kpis['roi'] - base_kpis['roi']


# --- DASHBOARD'U GÖSTER ---
if view == "📈 Dashboard":
    if 'optimization_message' in st.session_state:
        message_type, message_text = st.session_state.optimization_message
        if message_type == "success": st.success(message_text)
        elif message_type == "error": st.error(message_text)
        elif message_type == "warning": st.warning(message_text)
        del st.session_state.optimization_message

    st.header("Genel Performans Göstergeleri")
    kpi_cols = st.columns(4)
    main_kpi_label = "📈 Toplam Ciro" if simulation_mode == "Bütçe Odaklı" else "💸 Gereken Toplam Bütçe"; main_kpi_value = f"{sim_kpis['ciro']:,.0f} ₺" if simulation_mode == "Bütçe Odaklı" else f"{sim_kpis['harcama']:,.0f} ₺"
    delta_color_ciro = "positive" if ciro_delta >= 0 else "negative"; kpi_cols[0].markdown(f'<div class="kpi-card"><h3>{main_kpi_label}</h3><p class="value">{main_kpi_value}</p><p class="delta {delta_color_ciro}">{ciro_delta:+.2%}</p></div>', unsafe_allow_html=True)
    spend_label = "💸 Toplam Harcama" if simulation_mode == "Bütçe Odaklı" else "📈 Oluşacak Ciro"; spend_value = f"{sim_kpis['harcama']:,.0f} ₺" if simulation_mode == "Bütçe Odaklı" else f"{sim_kpis['ciro']:,.0f} ₺"; kpi_cols[1].markdown(f'<div class="kpi-card"><h3>{spend_label}</h3><p class="value">{spend_value}</p><p class="delta" style="opacity:0;">-</p></div>', unsafe_allow_html=True)
    delta_color_siparis = "positive" if siparis_delta >= 0 else "negative"; kpi_cols[2].markdown(f'<div class="kpi-card"><h3>🎯 Toplam Sipariş</h3><p class="value">{sim_kpis["siparis"]:,.0f}</p><p class="delta {delta_color_siparis}">{siparis_delta:+.2%}</p></div>', unsafe_allow_html=True)
    delta_color_roi = "positive" if roi_delta >= 0 else "negative"; kpi_cols[3].markdown(f'<div class="kpi-card"><h3>📊 Ortalama ROI</h3><p class="value">{sim_kpis["roi"]:.2f}x</p><p class="delta {delta_color_roi}">{roi_delta:+.2f}x</p></div>', unsafe_allow_html=True)
    st.divider()
    st.header("Detaylı Analiz")
    hide_zeros = st.checkbox("Sıfır değerli (veri olmayan) kombinasyonları gizle")
    display_df = sim_results_df
    if hide_zeros:
        spend_col = "Harcama (₺)" if simulation_mode == "Bütçe Odaklı" else "Gereken Harcama (₺)"
        display_df = sim_results_df[sim_results_df[spend_col] > 1]
    st.dataframe(display_df.style.format(precision=2), height=550)
    st.header("📊 Görselleştirmeler")
    viz_col1, viz_col2 = st.columns(2)
    with viz_col1:
        y_col = "Ciro (₺)" if simulation_mode == "Bütçe Odaklı" else "Oluşacak Ciro (₺)"
        fig1 = px.bar(sim_results_df.loc[sim_results_df[y_col]>0], x='Kanal', y=y_col, color='Persona', title='Kanallara Göre Ciro (Persona Kırılımı)'); fig1.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)'); st.plotly_chart(fig1, use_container_width=True)
    with viz_col2:
        y_col_treemap = "Ciro (₺)" if simulation_mode == "Bütçe Odaklı" else "Oluşacak Ciro (₺)"
        plot_df = sim_results_df[sim_results_df[y_col_treemap] > 0]
        if not plot_df.empty:
            fig2 = px.treemap(plot_df, path=[px.Constant("Tüm Kanallar"), 'Kanal', 'Persona'], values=y_col_treemap, color='ROI (x)', color_continuous_scale='RdYlGn', title="Ciro Dağılımı ve ROI Verimliliği"); fig2.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)'); st.plotly_chart(fig2, use_container_width=True)
    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        st.header("💾 Senaryo Yönetimi")
        save_col1, save_col2 = st.columns([3, 1]); scenario_name = save_col1.text_input("Kaydedilecek Senaryo Adı"); save_button = save_col2.button("Senaryoyu Kaydet", use_container_width=True)
        if save_button:
            existing_names = [s['name'] for s in load_scenarios_from_db()]
            if scenario_name and scenario_name not in existing_names:
                new_scenario = {"name": scenario_name,"inputs": {"Mod": simulation_mode, "Bütçe/Hedef": total_budget if simulation_mode.startswith("Bütçe") else target_orders, "Kampanya": campaign, "Çarpanlar": multipliers},"results": sim_kpis}
                save_scenario_to_db(new_scenario); st.success(f"'{scenario_name}' senaryosu kaydedildi!")
            elif not scenario_name: st.warning("Bir senaryo adı girin.")
            else: st.error(f"'{scenario_name}' adında bir senaryo zaten mevcut.")
        scenarios_from_db = load_scenarios_from_db()
        if scenarios_from_db:
            st.subheader("Karşılaştırma")
            if st.button("Tümünü Temizle", type="primary"): delete_all_scenarios_from_db(); st.rerun()
            scenario_names = [s['name'] for s in scenarios_from_db]; selected_scenarios_names = st.multiselect("Karşılaştırmak için senaryoları seçin:", options=scenario_names)
            if selected_scenarios_names:
                comparison_data = [];
                for scenario in scenarios_from_db:
                    if scenario['name'] in selected_scenarios_names:
                        res = scenario['results']; res['Senaryo Adı'] = scenario['name']; comparison_data.append(res)
                if comparison_data:
                    comparison_df = pd.DataFrame(comparison_data)
                    comparison_df = comparison_df.rename(columns={'ciro': 'Toplam Ciro (₺)', 'harcama': 'Toplam Harcama (₺)', 'siparis': 'Toplam Sipariş','roi': 'Ortalama ROI (x)', 'avg_cvr': 'Ortalama CVR (%)', 'avg_aov': 'Ortalama AOV (₺)'})
                    display_cols = ['Senaryo Adı', 'Toplam Ciro (₺)', 'Toplam Harcama (₺)', 'Toplam Sipariş', 'Ortalama ROI (x)', 'Ortalama CVR (%)', 'Ortalama AOV (₺)']
                    st.dataframe(comparison_df[display_cols].style.format({ 'Toplam Ciro (₺)': '{:,.0f} ₺', 'Toplam Harcama (₺)': '{:,.0f} ₺', 'Toplam Sipariş': '{:,.0f}', 'Ortalama ROI (x)': '{:.2f}x', 'Ortalama CVR (%)': '{:.2f}%', 'Ortalama AOV (₺)': '{:,.0f} ₺' }))
    with col2:
        st.header("🤖 Akıllı Asistan")
        if abs(ciro_delta) < 0.001 and abs(siparis_delta) < 0.001:
            st.info("📈 Stratejinizin etkisini görmek için kenar çubuğundan kanal çarpanlarını değiştirin.")
        else:
            comparison_df_for_analysis = sim_results_df.merge(base_results_df, on=['Kanal', 'Persona'], suffixes=('', '_base'))
            comparison_df_for_analysis['ROI_delta_pct'] = (comparison_df_for_analysis['ROI (x)'] - comparison_df_for_analysis['ROI (x)_base']) / (comparison_df_for_analysis['ROI (x)_base'] + 1e-6)
            comparison_df_for_analysis.replace([np.inf, -np.inf], np.nan, inplace=True)
            comparison_df_for_analysis.dropna(subset=['ROI_delta_pct'], inplace=True)
            if not comparison_df_for_analysis.empty:
                best_performer = comparison_df_for_analysis.loc[comparison_df_for_analysis['ROI_delta_pct'].idxmax()]
                worst_performer = comparison_df_for_analysis.loc[comparison_df_for_analysis['ROI_delta_pct'].idxmin()]
                st.subheader("Strateji Etki Analizi")
                ciro_arrow = "🟢 ▲" if ciro_delta >= 0 else "🔴 ▼"; ciro_text = "artırdı" if ciro_delta >= 0 else "azalttı"; best_arrow = "🟢 ▲"; worst_arrow = "🔴 ▼"
                st.markdown(f"""
                Mevcut stratejiniz, temel senaryoya kıyasla aşağıdaki etkileri yarattı:
                - **Genel Etki:** Toplam Ciro, **%{abs(ciro_delta)*100:.2f}** oranında {ciro_text}. {ciro_arrow}
                - **En Çok Kazanan Segment:** Stratejinizden en olumlu etkilenen **`{best_performer['Kanal']} - {best_performer['Persona']}`** segmenti oldu. Bu segmentin ROI değeri **%{best_performer['ROI_delta_pct']*100:.2f}** arttı. {best_arrow}
                - **En Çok Kaybeden Segment:** Stratejinizden en olumsuz etkilenen ise **`{worst_performer['Kanal']} - {worst_performer['Persona']}`** segmenti oldu. Bu segmentin ROI değeri **%{abs(worst_performer['ROI_delta_pct'])*100:.2f}** azaldı. {worst_arrow}
                """)
            else: st.info("Strateji etki analizi için yeterli veri bulunamadı.")