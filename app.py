import json
from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(page_title='RL Firewall Evaluation', layout='wide')
st.title('RL Firewall — Offline Policy Evaluation')
st.caption('Synthetic simulator only. This dashboard does not control or monitor real network traffic.')
root=Path(__file__).resolve().parents[1]
summary_file=root/'results'/'summary.json'; episodes_file=root/'results'/'evaluation_episodes.csv'
if not summary_file.exists() or not episodes_file.exists():
    st.warning('Run the experiment from the project root to create results/summary.json and evaluation_episodes.csv.')
    st.stop()
summary=pd.DataFrame(json.loads(summary_file.read_text())); raw=pd.read_csv(episodes_file)
st.subheader('Aggregate evaluation')
st.dataframe(summary, use_container_width=True, hide_index=True)
cols=st.columns(2)
with cols[0]:
    st.subheader('Mean reward (95% bootstrap CI)')
    chart=summary.set_index('method')[['mean_reward','reward_ci95_low','reward_ci95_high']]
    st.dataframe(chart, use_container_width=True)
    st.bar_chart(summary.set_index('method')['mean_reward'])
with cols[1]:
    st.subheader('Detection and disruption metrics')
    st.bar_chart(summary.set_index('method')[['recall','false_positive_rate','precision']])
st.subheader('Episode rewards')
st.line_chart(raw.pivot(index='episode',columns='method',values='reward'))
st.subheader('Policy action mix')
action_cols=['action_allow_fraction','action_rate_limit_fraction','action_quarantine_fraction']
if all(c in summary for c in action_cols): st.bar_chart(summary.set_index('method')[action_cols])
st.info('Results are simulator-specific. Bootstrap intervals cover evaluation episodes for this trained agent, not variation between independently trained agents.')
