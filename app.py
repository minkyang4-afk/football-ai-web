import streamlit as st
import pandas as pd
import numpy as np
from scipy.stats import poisson

# --- 页面配置 ---
st.set_page_config(page_title="足彩分析助手", page_icon="⚽")

st.title("⚽ 足球比赛泊松分布预测")

# --- 核心算法 ---
def calculate_probabilities(home_avg_goal, away_avg_goal, home_avg_lose, away_avg_lose):
    # 模拟联赛平均数据 (可以根据实际联赛调整)
    league_home_goals = 1.5
    league_away_goals = 1.2
    
    # 计算攻击/防守系数
    home_att_strength = home_avg_goal / league_home_goals
    away_def_strength = away_avg_lose / league_away_goals
    
    away_att_strength = away_avg_goal / league_away_goals
    home_def_strength = home_avg_lose / league_home_goals
    
    # 计算预期进球 (xG)
    home_xg = home_att_strength * away_def_strength * league_home_goals
    away_xg = away_att_strength * home_def_strength * league_away_goals
    
    return home_xg, away_xg

# --- 侧边栏输入 ---
st.sidebar.header("数据输入")
home_team = st.sidebar.text_input("主队名称", "主队")
h_goal = st.sidebar.number_input("主队近期场均进球", 0.0, 5.0, 1.8)
h_lose = st.sidebar.number_input("主队近期场均失球", 0.0, 5.0, 0.8)

st.sidebar.markdown("---")

away_team = st.sidebar.text_input("客队名称", "客队")
a_goal = st.sidebar.number_input("客队近期场均进球", 0.0, 5.0, 1.2)
a_lose = st.sidebar.number_input("客队近期场均失球", 0.0, 5.0, 1.5)

# --- 分析按钮 ---
if st.button("开始预测"):
    h_xg, a_xg = calculate_probabilities(h_goal, a_goal, h_lose, a_lose)
    
    st.write(f"### 📊 预期进球 (xG)")
    col1, col2 = st.columns(2)
    col1.metric(home_team, f"{h_xg:.2f}")
    col2.metric(away_team, f"{a_xg:.2f}")
    
    # 计算胜率矩阵
    max_goals = 6
    probs = np.zeros((max_goals, max_goals))
    for i in range(max_goals):
        for j in range(max_goals):
            probs[i][j] = poisson.pmf(i, h_xg) * poisson.pmf(j, a_xg)
            
    home_win = np.sum(np.tril(probs, -1))
    draw = np.sum(np.diag(probs))
    away_win = np.sum(np.triu(probs, 1))
    
    st.write("### 📈 胜率分析")
    st.progress(int(home_win*100))
    st.caption(f"主胜概率: {home_win*100:.1f}%")
    
    st.progress(int(draw*100))
    st.caption(f"平局概率: {draw*100:.1f}%")
    
    st.progress(int(away_win*100))
    st.caption(f"客胜概率: {away_win*100:.1f}%")