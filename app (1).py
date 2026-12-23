import streamlit as st
import pandas as pd
import numpy as np
import pydeck as pdk
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="지역 경제 격차 한눈에 보기", layout="wide")

st.title("우리나라 지역 경제 격차 한눈에 보기")
st.caption("지역내총생산 · 고용률 · 인구수를 지도와 그래프로 쉽게 비교하고, 2027~2030년까지 예측합니다.")

# 데이터 불러오기
@st.cache_data
def load_data():
    df = pd.read_csv("economy_data.csv")
    df["grdp"] = pd.to_numeric(df["grdp"], errors="coerce")
    df["employment"] = pd.to_numeric(df["employment"], errors="coerce")
    df["population"] = pd.to_numeric(df["population"], errors="coerce")
    return df

df = load_data()

# 지역 좌표 (세종 포함)
coords = {
    "11": [37.5665, 126.9780],  # 서울
    "26": [35.1796, 129.0756],  # 부산
    "27": [35.8714, 128.6014],  # 대구
    "28": [37.4563, 126.7052],  # 인천
    "29": [35.1595, 126.8526],  # 광주
    "30": [36.3504, 127.3845],  # 대전
    "31": [35.5384, 129.3114],  # 울산
    "36": [36.4800, 127.2890],  # 세종
    "41": [37.4138, 127.5183],  # 경기
    "42": [37.8228, 128.1555],  # 강원
    "43": [36.6357, 127.4917],  # 충북
    "44": [36.5184, 126.8000],  # 충남
    "45": [35.8200, 127.1080],  # 전북
    "46": [34.8161, 126.4630],  # 전남
    "47": [36.5760, 128.5056],  # 경북
    "48": [35.4606, 128.2132],  # 경남
    "50": [33.4996, 126.5312],  # 제주
}

# 공식 전체 명칭
full_name_map = {
    "11": "서울특별시",
    "26": "부산광역시",
    "27": "대구광역시",
    "28": "인천광역시",
    "29": "광주광역시",
    "30": "대전광역시",
    "31": "울산광역시",
    "36": "세종특별자치시",
    "41": "경기도",
    "42": "강원특별자치도",
    "43": "충청북도",
    "44": "충청남도",
    "45": "전북특별자치도",
    "46": "전라남도",
    "47": "경상북도",
    "48": "경상남도",
    "50": "제주특별자치도",
}

# 사이드바
st.sidebar.header("무엇을 볼까요?")
indicator = st.sidebar.selectbox(
    "보고 싶은 지표",
    options=["grdp", "employment", "population"],
    format_func=lambda x: {
        "grdp": "지역내총생산",
        "employment": "고용률",
        "population": "인구수"
    }[x]
)

# 연도 선택 (2026~2030)
all_years = list(range(2026, 2031))
year = st.sidebar.selectbox("연도 선택", options=all_years, index=4)

indicator_name = {
    "grdp": "지역내총생산",
    "employment": "고용률",
    "population": "인구수"
}[indicator]

unit_text = {
    "grdp": "",
    "employment": "%",
    "population": "명"
}[indicator]

# ========== 핵심 수정 부분: 연도마다 예측값을 새로 계산 ==========
def get_predicted_values(selected_year, indicator):
    """선택한 연도에 맞춰 지역별 예측값을 새로 계산"""
    latest_year = df["year"].max()
    base_df = df[df["year"] == latest_year].copy()
    
    pred_values = []
    for _, row in base_df.iterrows():
        region_code = row["region_code"]
        region_df = df[df["region_code"] == region_code].sort_values("year")
        
        X = region_df[["year"]].values
        y = region_df[indicator].values
        
        model = LinearRegression()
        model.fit(X, y)
        
        # 여기서 selected_year를 직접 사용 → 연도마다 다른 값 나옴
        pred = model.predict([[selected_year]])[0]
        pred_values.append(pred)
    
    result = base_df.copy()
    result["value"] = pred_values
    return result

# 실제 데이터가 있는지 확인
has_real_data = year in df["year"].values

if has_real_data:
    year_df = df[df["year"] == year].copy()
    year_df["value"] = year_df[indicator]
else:
    year_df = get_predicted_values(year, indicator)

# 전체 명칭 + 좌표 추가
year_df["region_code_str"] = year_df["region_code"].astype(str)
year_df["full_name"] = year_df["region_code_str"].map(full_name_map).fillna(year_df["region_name"])
year_df["lat"] = year_df["region_code_str"].map(lambda x: coords.get(x, [36.5, 127.8])[0])
year_df["lon"] = year_df["region_code_str"].map(lambda x: coords.get(x, [36.5, 127.8])[1])

# 막대 높이 조절
if indicator == "population":
    year_df["bar_height"] = year_df["value"] / 35000
elif indicator == "grdp":
    year_df["bar_height"] = year_df["value"] / 220
else:
    year_df["bar_height"] = year_df["value"] * 1.8

# 화면 구성
col1, col2 = st.columns([2, 1])

with col1:
    if has_real_data:
        st.subheader(f"{year}년 지역별 {indicator_name}")
        st.write(f"막대가 높을수록 **{indicator_name}**이(가) 큰 지역입니다.")
    else:
        st.subheader(f"{year}년 지역별 {indicator_name} (예측)")
        st.write(f"이 연도는 실제 데이터가 없어 **{year}년 예측값**으로 보여줍니다.")

    column_layer = pdk.Layer(
        "ColumnLayer",
        data=year_df,
        get_position=["lon", "lat"],
        get_elevation="bar_height",
        elevation_scale=100,
        radius=16000,
        get_fill_color=[30, 100, 255, 210],
        pickable=True,
        auto_highlight=True,
        extruded=True,
    )

    text_layer = pdk.Layer(
        "TextLayer",
        data=year_df,
        get_position=["lon", "lat"],
        get_text="full_name",
        get_size=12,
        get_color=[15, 15, 15],
        get_angle=0,
        get_text_anchor="middle",
        get_alignment_baseline="bottom",
        billboard=True,
    )

    view_state = pdk.ViewState(
        latitude=36.35,
        longitude=127.85,
        zoom=6.4,
        pitch=50,
        bearing=5
    )

    r = pdk.Deck(
        layers=[column_layer, text_layer],
        initial_view_state=view_state,
        tooltip={
            "html": "<b>{full_name}</b><br/>값: {value:.1f}",
            "style": {"color": "white", "backgroundColor": "#1e3a8a", "fontSize": "13px"}
        },
        map_style="https://basemaps.cartocdn.com/gl/voyager-gl-style/style.json"
    )

    st.pydeck_chart(r, use_container_width=True)

with col2:
    st.subheader("지역 선택 → 예측 결과")

    selected_name = st.selectbox(
        "지역을 선택하세요",
        options=year_df["full_name"].tolist()
    )

    selected_code = year_df[year_df["full_name"] == selected_name]["region_code"].values[0]
    region_df = df[df["region_code"] == selected_code].sort_values("year")

    # 예측 모델
    X = region_df[["year"]].values
    y = region_df[indicator].values
    model = LinearRegression()
    model.fit(X, y)

    future_years = np.array([[2027], [2028], [2029], [2030]])
    preds = model.predict(future_years)

    # 차트 데이터
    hist = region_df[["year", indicator]].rename(columns={indicator: "값"})
    hist["구분"] = "실제"

    pred_df = pd.DataFrame({
        "year": [2027, 2028, 2029, 2030],
        "값": np.round(preds, 1),
        "구분": "예측"
    })

    chart_df = pd.concat([hist, pred_df], ignore_index=True)

    st.write(f"**{selected_name}**의 {indicator_name} 변화")
    st.line_chart(chart_df, x="year", y="값", color="구분")

    st.write("### 2027~2030년 예측 결과")
    
    last_real = float(region_df[indicator].iloc[-1])
    
    for i, y in enumerate([2027, 2028, 2029, 2030]):
        pred_val = float(preds[i])
        diff = pred_val - last_real
        diff_text = f"+{diff:.1f}" if diff > 0 else f"{diff:.1f}"
        
        st.metric(
            label=f"{y}년 예상 {indicator_name}",
            value=f"{pred_val:,.1f}{unit_text}",
            delta=f"최근 실제값 대비 {diff_text}"
        )

    # 쉬운 설명
    pred_2030 = float(preds[-1])
    diff_2030 = pred_2030 - last_real

    if indicator == "population":
        if diff_2030 > 0:
            st.success(f"2030년에는 **인구수가** 최근 실제값보다 약 {abs(diff_2030):,.0f}명 더 많아질 것으로 보입니다.")
        else:
            st.warning(f"2030년에는 **인구수가** 최근 실제값보다 약 {abs(diff_2030):,.0f}명 줄어들 것으로 보입니다.")
    elif indicator == "employment":
        if diff_2030 > 0:
            st.success(f"2030년에는 **고용률이** 최근 실제값보다 약 {abs(diff_2030):.1f}%p 높아질 것으로 보입니다.")
        else:
            st.warning(f"2030년에는 **고용률이** 최근 실제값보다 약 {abs(diff_2030):.1f}%p 낮아질 것으로 보입니다.")
    else:
        if diff_2030 > 0:
            st.success(f"2030년에는 **지역내총생산이** 최근 실제값보다 약 {abs(diff_2030):,.0f} 높아질 것으로 보입니다.")
        else:
            st.warning(f"2030년에는 **지역내총생산이** 최근 실제값보다 약 {abs(diff_2030):,.0f} 낮아질 것으로 보입니다.")

# 순위 표
st.subheader(f"{year}년 {indicator_name} 높은 지역 순위")
rank_df = year_df[["full_name", "value"]].sort_values("value", ascending=False).reset_index(drop=True)
rank_df.index = rank_df.index + 1
rank_df = rank_df.rename(columns={"full_name": "지역", "value": indicator_name})
st.dataframe(rank_df, use_container_width=True)

st.caption("※ 이 데이터는 예시입니다. 실제 발표에는 통계청(KOSIS) 공식 자료를 사용하세요.")
