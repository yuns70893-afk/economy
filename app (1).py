import streamlit as st
import pandas as pd
import numpy as np
import pydeck as pdk
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="지역 경제 격차 한눈에 보기", layout="wide")

st.title("우리나라 지역 경제 격차 한눈에 보기")
st.caption("지역내총생산 · 고용률 · 인구수를 지도와 그래프로 쉽게 비교하고, 2027~2030년까지 예측합니다.")

# 실제 데이터로 인정할 마지막 연도 (이후 연도의 행은 무시하고 새로 예측)
LAST_ACTUAL_YEAR = 2026
FUTURE_YEARS = [2027, 2028, 2029, 2030]


# 데이터 불러오기
@st.cache_data
def load_data():
    df = pd.read_csv("economy_data.csv")
    for col in ["year", "grdp", "employment", "population"]:
        # "1,234" 처럼 쉼표가 있는 숫자도 읽기
        df[col] = pd.to_numeric(df[col].astype(str).str.replace(",", ""), errors="coerce")
    df = df.dropna(subset=["year", "region_code"])
    df["year"] = df["year"].astype(int)
    df["region_code"] = df["region_code"].astype(str).str.replace(r"\.0$", "", regex=True)
    return df[df["year"] <= LAST_ACTUAL_YEAR]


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

indicator_name = {"grdp": "지역내총생산", "employment": "고용률", "population": "인구수"}[indicator]
unit_text = {"grdp": "", "employment": "%", "population": "명"}[indicator]
diff_unit = {"grdp": "", "employment": "%p", "population": "명"}[indicator]


def get_series(region_code):
    """한 지역의 연도별 실제값"""
    region_df = df[df["region_code"] == region_code]
    return region_df.groupby("year")[indicator].mean().dropna()


def get_value(series, target_year):
    """실제값이 있으면 실제값, 없으면 추세선 예측값"""
    if target_year in series.index:
        return float(series[target_year])
    if len(series) < 2:  # 1개 연도만으로는 추세를 알 수 없음
        return np.nan
    model = LinearRegression()
    model.fit(series.index.to_numpy().reshape(-1, 1), series.to_numpy())
    return float(model.predict([[target_year]])[0])


series_by_code = {code: get_series(code) for code in df["region_code"].unique()}

# 데이터 점검: 값이 같게 나올 수밖에 없는 경우 알려주기
too_short = [c for c, s in series_by_code.items() if len(s) < 2]
flat = [c for c, s in series_by_code.items() if len(s) >= 2 and s.nunique() == 1]
if too_short:
    names = ", ".join(full_name_map.get(c, c) for c in too_short)
    st.error(f"{indicator_name} 데이터가 2개 연도 미만이라 예측할 수 없는 지역: {names}. "
             "economy_data.csv에 과거 연도 데이터를 추가하세요.")
if flat:
    names = ", ".join(full_name_map.get(c, c) for c in flat)
    st.warning(f"모든 연도의 {indicator_name} 값이 똑같아 예측값도 같게 나오는 지역: {names}")

# 선택한 연도의 지역별 값 만들기
year_df = df.sort_values("year").drop_duplicates("region_code", keep="last").copy()
year_df["value"] = [get_value(series_by_code[c], year) for c in year_df["region_code"]]
year_df = year_df.dropna(subset=["value"])

if year_df.empty:
    st.info(f"{year}년에 표시할 값이 없습니다.")
    st.stop()

has_real_data = bool((df.loc[df[indicator].notna(), "year"] == year).any())

# 전체 명칭 + 좌표 추가
year_df["full_name"] = year_df["region_code"].map(full_name_map).fillna(year_df["region_name"])
year_df["lat"] = year_df["region_code"].map(lambda x: coords.get(x, [36.5, 127.8])[0])
year_df["lon"] = year_df["region_code"].map(lambda x: coords.get(x, [36.5, 127.8])[1])
year_df["value_text"] = year_df["value"].map(lambda v: f"{v:,.1f}{unit_text}")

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
        st.write(f"막대가 높을수록 **{indicator_name}** 값이 큰 지역입니다.")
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
        get_text_anchor='"middle"',
        get_alignment_baseline='"bottom"',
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
            "html": "<b>{full_name}</b><br/>값: {value_text}",
            "style": {"color": "white", "backgroundColor": "#1e3a8a", "fontSize": "13px"}
        },
        map_style="https://basemaps.cartocdn.com/gl/voyager-gl-style/style.json"
    )

    st.pydeck_chart(r, use_container_width=True)

with col2:
    st.subheader("지역 선택 → 예측 결과")

    selected_name = st.selectbox("지역을 선택하세요", options=year_df["full_name"].tolist())
    selected_code = year_df.loc[year_df["full_name"] == selected_name, "region_code"].iloc[0]
    series = series_by_code[selected_code]

    last_year = int(series.index.max())
    last_real = float(series.iloc[-1])

    def diff_text(diff):
        return f"{diff:+,.1f}{diff_unit}"

    # 사이드바에서 고른 연도의 값
    selected_value = get_value(series, year)
    st.metric(
        label=f"{year}년 {indicator_name}" + ("" if year in series.index else " (예측)"),
        value=f"{selected_value:,.1f}{unit_text}",
        delta=None if year == last_year else f"{last_year}년 대비 {diff_text(selected_value - last_real)}",
    )

    # 차트 데이터
    hist = pd.DataFrame({"year": series.index, "값": series.to_numpy(), "구분": "실제"})
    future = [y for y in FUTURE_YEARS if y > last_year]
    preds = [get_value(series, y) for y in future]
    pred_df = pd.DataFrame({"year": future, "값": np.round(preds, 1), "구분": "예측"})
    chart_df = pd.concat([hist, pred_df], ignore_index=True).dropna(subset=["값"])

    st.write(f"**{selected_name}**의 {indicator_name} 변화")
    st.line_chart(chart_df, x="year", y="값", color="구분")

    if len(series) >= 2:
        st.write("### 2027~2030년 예측 결과")
        for pred_year, pred_val in zip(future, preds):
            st.metric(
                label=f"{pred_year}년 예상 {indicator_name}",
                value=f"{pred_val:,.1f}{unit_text}",
                delta=f"{last_year}년 대비 {diff_text(pred_val - last_real)}",
            )

# 순위 표
st.subheader(f"{year}년 {indicator_name} 높은 지역 순위")
rank_df = year_df[["full_name", "value"]].sort_values("value", ascending=False).reset_index(drop=True)
rank_df.index = rank_df.index + 1
rank_df["value"] = rank_df["value"].round(1)
rank_df = rank_df.rename(columns={"full_name": "지역", "value": indicator_name})
st.dataframe(rank_df, use_container_width=True)

st.caption("※ 이 데이터는 예시입니다. 실제 발표에는 통계청(KOSIS) 공식 자료를 사용하세요.")
