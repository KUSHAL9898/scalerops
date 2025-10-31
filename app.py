import streamlit as st
import pandas as pd
import plotly.express as px
import os

# -------------------- Helper functions --------------------
DATE_COL = "created_at"

def load_data(path_or_buffer):
    df = pd.read_csv(path_or_buffer, parse_dates=[DATE_COL])
    df['status'] = df['status'].str.title().fillna('Pending')
    df['team'] = df['team'].str.title()
    df['est_hours'] = pd.to_numeric(df['est_hours'], errors='coerce').fillna(0)
    df['actual_hours'] = pd.to_numeric(df['actual_hours'], errors='coerce').fillna(0)
    return df

def compute_kpis(df):
    total = len(df)
    completed = len(df[df['status']=="Completed"])
    completion = round((completed/total)*100,2) if total else 0
    avg_est = round(df['est_hours'].mean(),2)
    avg_act = round(df['actual_hours'].mean(),2)
    team_summary = df.groupby('team').agg(
        total=('task_id','count'),
        completed=('status',lambda x:(x=='Completed').sum()),
        avg_actual=('actual_hours','mean')
    ).reset_index()
    return total, completed, completion, avg_est, avg_act, team_summary

def detect_bottlenecks(df):
    res=[]
    team_status=df.groupby(['team','status']).size().unstack(fill_value=0)
    for team in team_status.index:
        tot=team_status.loc[team].sum()
        comp=team_status.loc[team].get('Completed',0)
        if tot>0 and (tot-comp)/tot>=0.3:
            res.append(f"{team} has {int(((tot-comp)/tot)*100)}% incomplete tasks")
    over=df[df['actual_hours']>1.5*df['est_hours']]
    for _,r in over.head(3).iterrows():
        res.append(f"'{r['task_title']}' in {r['team']} overran ({r['actual_hours']}h vs {r['est_hours']}h)")
    return res

def rule_summary(df):
    t, c, cr, _, _, _ = compute_kpis(df)
    b = detect_bottlenecks(df)
    msg=[f"Tasks: {t}, Completed: {c} ({cr}%)"]
    if b: 
        msg.append("Bottlenecks:")
        for x in b: msg.append(f"- {x}")
    else: msg.append("No bottlenecks detected.")
    return "\n".join(msg)

# -------------------- Streamlit UI --------------------
st.set_page_config(page_title="ScalerOps Dashboard", layout="wide")
st.title("📊 ScalerOps — Operational Dashboard")

st.sidebar.header("Data Input")
choice=st.sidebar.radio("Choose data source",["Use sample data","Upload CSV"])
if choice=="Use sample data":
    if not os.path.exists("sample_data.csv"): st.stop()
    df=load_data("sample_data.csv")
else:
    file=st.sidebar.file_uploader("Upload CSV",type="csv")
    if file: df=load_data(file)
    else:
        st.warning("No file uploaded. Using sample.")
        df=load_data("sample_data.csv")

with st.expander("View raw data"): st.dataframe(df)

t,c,cr,aest,aact,team=compute_kpis(df)
c1,c2,c3,c4=st.columns(4)
c1.metric("Total Tasks",t)
c2.metric("Completed",f"{c} ({cr}%)")
c3.metric("Avg Est. Hours",aest)
c4.metric("Avg Actual Hours",aact)

st.subheader("Team Summary")
st.dataframe(team)
st.plotly_chart(px.bar(team,x='team',y='total',title='Tasks per Team'),use_container_width=True)
status_counts = df['status'].value_counts().reset_index()
status_counts.columns = ['status', 'count']
st.plotly_chart(px.pie(status_counts, names='status', values='count', title='Status Distribution'),
                use_container_width=True)


st.subheader("Automated Summary")
st.code(rule_summary(df),language="text")

teams=["All"]+sorted(df['team'].unique())
sel_team=st.selectbox("Filter by team",teams)
f=df.copy()
if sel_team!="All": f=f[f['team']==sel_team]
st.dataframe(f)
st.download_button("Download Filtered CSV",data=f.to_csv(index=False).encode(),
                   file_name="filtered.csv",mime="text/csv")

# Optional GPT summary
st.subheader("Optional: GPT Summary")
if st.checkbox("Use GPT (requires OPENAI_API_KEY)"):
    try:
        import openai
        if not os.getenv("OPENAI_API_KEY"):
            st.error("Set OPENAI_API_KEY environment variable first.")
        else:
            openai.api_key=os.getenv("OPENAI_API_KEY")
            prompt=f"Summarize this operations data and give 3 improvement tips:\n{df.to_csv(index=False)}"
            resp=openai.ChatCompletion.create(
                model="gpt-4o-mini",
                messages=[{"role":"user","content":prompt}],
                max_tokens=300,temperature=0.3)
            st.text_area("GPT Summary",resp.choices[0].message.content,height=250)
    except Exception as e:
        st.error(f"Error: {e}")

st.caption("Built for Scaler — Generalist Intern interview demo.")
