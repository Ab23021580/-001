import os
import numpy as np
import pandas as pd
import streamlit as st
import folium
from streamlit_folium import st_folium
from recommenders import RestaurantRecommenderEngine

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_DIR = os.path.join(BASE_DIR, "outputs")

TAIPEI_DISTRICTS = {
    "大安區": (25.0260, 121.5436),
    "信義區": (25.0330, 121.5654),
    "中山區": (25.0636, 121.5335),
    "中正區": (25.0324, 121.5183),
    "松山區": (25.0497, 121.5772),
    "萬華區": (25.0349, 121.4997),
}

MEAL_PERIODS = ["早午餐", "午餐", "晚餐", "宵夜"]
OCCASIONS = ["獨自", "約會", "聚餐", "親子"]

TAIPEI_LANDMARKS = {
    "使用預設位置 (依用戶/區域)": None,
    "台北車站": (25.0478, 121.5170),
    "捷運忠孝復興站 (東區)": (25.0416, 121.5438),
    "台北 101 / 世貿": (25.0339, 121.5645),
    "捷運中山站 (南西商圈)": (25.0527, 121.5204),
    "西門町商圈": (25.0421, 121.5081),
    "公館 / 台大商圈": (25.0149, 121.5342),
    "松山文創 / 國父紀念館": (25.0437, 121.5605),
    "大安森林公園": (25.0297, 121.5363),
}

st.set_page_config(page_title="台北餐廳推薦系統 Demo", page_icon="🍽️", layout="wide")

st.markdown(
    """
    <style>
    @media (max-width: 900px) {
        h1 { font-size: 2.0rem !important; line-height: 1.15 !important; }
        [data-testid="stMetricValue"] { font-size: 1.35rem; }
    }
    [data-testid="stMetric"] {
        background: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.18);
        border-radius: 0.75rem;
        padding: 0.75rem 0.9rem;
    }
    [data-testid="stMetricLabel"] { opacity: 0.8; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_engine(_version="v3"):
    restaurants = pd.read_csv(os.path.join(DATA_DIR, "restaurants.csv"))
    users = pd.read_csv(os.path.join(DATA_DIR, "users.csv"))
    ratings = pd.read_csv(os.path.join(DATA_DIR, "ratings.csv"))
    engine = RestaurantRecommenderEngine(restaurants, users, ratings)
    return restaurants, users, ratings, engine


with st.spinner("正在初始化推薦引擎..."):
    restaurants_df, users_df, ratings_df, engine = load_engine("v3")

RESTAURANT_NAMES = dict(zip(restaurants_df["restaurant_id"], restaurants_df["name"]))


def compute_ild(rec_df):
    """計算推薦清單的 ILD：兩兩餐廳內容距離的平均"""
    if len(rec_df) < 2:
        return 0.0
    rec_idx = [engine.r2idx[rid] for rid in rec_df["restaurant_id"] if rid in engine.r2idx]
    n_rec = len(rec_idx)
    if n_rec < 2:
        return 0.0
    sim = engine.item_sim_matrix[np.ix_(rec_idx, rec_idx)]
    avg_sim = float((sim.sum() - np.trace(sim)) / (n_rec * (n_rec - 1)))
    return 1.0 - avg_sim

if "session_liked" not in st.session_state:
    st.session_state.session_liked = []
if "session_disliked" not in st.session_state:
    st.session_state.session_disliked = []
if "map_custom_loc" not in st.session_state:
    st.session_state.map_custom_loc = None
if "last_processed_click" not in st.session_state:
    st.session_state.last_processed_click = None
if "landmark_choice" not in st.session_state:
    st.session_state.landmark_choice = "使用預設位置 (依用戶/區域)"


def _on_landmark_change():
    st.session_state.map_custom_loc = None

st.title("🍽️ 情境感知混合式餐廳推薦系統 Demo")
st.caption("推薦系統導論期末報告｜結合 SVD / Item-KNN 協同過濾、內容相似度、地理距離衰減與時段情境感知")
st.caption(
    f"📦 資料集：**{len(restaurants_df)}** 家餐廳　|　"
    f"**{len(users_df)}** 位使用者　|　"
    f"**{len(ratings_df):,}** 筆評分"
)

with st.expander("🚀 3 分鐘 Demo 操作指南", expanded=False):
    st.markdown(
        """
        1. **選擇使用者**：既有使用者會帶入歷史偏好；新用戶模式模擬冷啟動。
        2. **調整用餐條件**：菜系、時段、情境、預算與最大距離。
        3. **選擇推薦引擎**：Hybrid / SVD / Item-KNN / Content / Popularity。
        4. **啟用 MMR**：調整 λ，觀察 ILD 與菜系多樣性的變化。
        5. **按 👍 / 👎**：即時重排，不需重新訓練模型。
        6. **切換 Tab**：查看離線實驗與資料集探索。
        """
    )

tab1, tab2, tab3 = st.tabs(["📍 互動推薦與地圖", "📊 模型實驗與消融分析", "🗂️ 資料集探索 (EDA)"])

with tab1:
    with st.sidebar:
        st.header("⚙️ 推薦條件設定")
        st.markdown("#### 👤 使用者與情境")
        mode = st.radio("使用者模式", ["既有使用者 (個人化歷史)", "新用戶測試 (冷啟動)"])

        if mode == "既有使用者 (個人化歷史)":
            user_options = [
                f"{r['user_id']} ({r['home_district']} / 偏好:{r['preferred_cuisines']})"
                for _, r in users_df.iterrows()
            ]
            selected_label = st.selectbox("選擇使用者", user_options)
            selected_uid = selected_label.split(" ")[0]
            u_row = users_df[users_df["user_id"] == selected_uid].iloc[0]
            default_lat, default_lon = float(u_row["home_lat"]), float(u_row["home_lon"])
            default_loc_label = f"用戶常駐地：{u_row['home_district']}"
            default_budget = int(u_row["budget_level"])
            default_cuisines = u_row["preferred_cuisines"].split(",")
            default_meal = u_row.get("preferred_meal_period", "晚餐")
            default_occasion = u_row.get("preferred_occasion", "聚餐")
            hist_cnt = len(ratings_df[ratings_df["user_id"] == selected_uid])
            st.info(
                f"目前選取：**{selected_uid}**\n\n"
                f"常駐區域：{u_row['home_district']}　|　歷史評分：{hist_cnt} 筆\n\n"
                f"常態偏好：{default_meal} / {default_occasion}"
            )
        else:
            selected_uid = "NEW_USER"
            district_choice = st.selectbox("目前所在區域", list(TAIPEI_DISTRICTS.keys()))
            default_lat, default_lon = TAIPEI_DISTRICTS[district_choice]
            default_loc_label = f"行政區：{district_choice}"
            default_budget = 2
            default_cuisines = ["日式料理", "火鍋"]
            default_meal = "晚餐"
            default_occasion = "聚餐"

        st.selectbox(
            "📍 快速切換台北地標 / 捷運站",
            list(TAIPEI_LANDMARKS.keys()),
            key="landmark_choice",
            on_change=_on_landmark_change,
        )

        if st.session_state.map_custom_loc is not None:
            active_lat, active_lon = st.session_state.map_custom_loc
            loc_source = "地圖自訂座標"
        elif TAIPEI_LANDMARKS.get(st.session_state.landmark_choice) is not None:
            active_lat, active_lon = TAIPEI_LANDMARKS[st.session_state.landmark_choice]
            loc_source = f"地標：{st.session_state.landmark_choice}"
        else:
            active_lat, active_lon = default_lat, default_lon
            loc_source = default_loc_label

        if st.session_state.map_custom_loc is not None or st.session_state.landmark_choice != "使用預設位置 (依用戶/區域)":
            if st.button("📍 恢復預設位置", use_container_width=True):
                st.session_state.map_custom_loc = None
                st.session_state.landmark_choice = "使用預設位置 (依用戶/區域)"
                st.rerun()

        st.markdown("#### 🎯 用餐條件")
        all_cuisines = sorted(restaurants_df["cuisine"].unique().tolist())
        chosen_cuisines = st.multiselect("想吃的菜系 (可複選)", all_cuisines, default=default_cuisines)

        col_ctx1, col_ctx2 = st.columns(2)
        with col_ctx1:
            meal_period = st.selectbox(
                "用餐時段",
                MEAL_PERIODS,
                index=MEAL_PERIODS.index(default_meal) if default_meal in MEAL_PERIODS else 2,
            )
        with col_ctx2:
            occasion = st.selectbox(
                "用餐情境",
                OCCASIONS,
                index=OCCASIONS.index(default_occasion) if default_occasion in OCCASIONS else 2,
            )

        budget_level = st.select_slider(
            "預算等級",
            options=[1, 2, 3, 4],
            value=default_budget,
            format_func=lambda x: {1: "$ (120~250元)", 2: "$$ (260~500元)", 3: "$$$ (550~950元)", 4: "$$$$ (1000元+)"}[x],
        )
        st.divider()
        st.markdown("#### 🧠 引擎與多樣性")
        method_options = {
            "Hybrid Context-Aware（混合情境感知）": "hybrid",
            "SVD（矩陣分解）": "svd",
            "Item-KNN（物品協同過濾）": "item_knn",
            "Content-Based（內容過濾）": "content",
            "Popularity（熱門度）": "popularity",
        }
        method_label = st.selectbox("推薦引擎", list(method_options.keys()))
        method = method_options[method_label]

        use_mmr = st.checkbox("啟用多樣性重排（MMR）", value=False)
        mmr_lambda = 0.60
        if use_mmr:
            mmr_lambda = st.slider(
                "多樣性強度（λ 越低越多樣）",
                min_value=0.50,
                max_value=0.95,
                value=0.60,
                step=0.05,
                help="λ=1 代表只看預測分數；λ 越低越傾向推薦不同菜系與風格的餐廳。",
            )
            st.caption("MMR 會在分數相近的候選中，優先選擇與已選餐廳差異較大的結果。")
        else:
            st.caption("目前為純分數排序；開啟 MMR 可降低推薦清單的同質化。")

        st.divider()
        max_dist = st.slider("最大搜尋距離 (公里)", 1.0, 10.0, 4.5, 0.5)
        top_k = st.slider("推薦餐廳數量 (Top-K)", 3, 10, 5)
        view_mode = st.radio("結果呈現", ["卡片", "精簡表格"], horizontal=True)

        mmr_note = f"｜MMR λ={mmr_lambda:.2f}" if use_mmr else ""
        st.caption(f"🧠 目前引擎：**{method_label}**{mmr_note}")

        st.divider()
        st.subheader("💬 即時互動回饋狀態")
        st.caption(
            f"本次已按讚：**{len(st.session_state.session_liked)}** 家　|　"
            f"已略過：**{len(st.session_state.session_disliked)}** 家"
        )
        liked_names = [RESTAURANT_NAMES.get(rid, rid) for rid in st.session_state.session_liked]
        disliked_names = [RESTAURANT_NAMES.get(rid, rid) for rid in st.session_state.session_disliked]
        if liked_names:
            with st.popover(f"👍 已按讚 {len(liked_names)} 家（點擊管理）", use_container_width=True):
                for rid in list(st.session_state.session_liked):
                    row_col, del_col = st.columns([4, 1])
                    row_col.caption(RESTAURANT_NAMES.get(rid, rid))
                    if del_col.button("✕", key=f"unlike_{rid}", help="移除這筆讚"):
                        st.session_state.session_liked.remove(rid)
                        st.rerun()
        if disliked_names:
            with st.popover(f"👎 已略過 {len(disliked_names)} 家（點擊管理）", use_container_width=True):
                for rid in list(st.session_state.session_disliked):
                    row_col, del_col = st.columns([4, 1])
                    row_col.caption(RESTAURANT_NAMES.get(rid, rid))
                    if del_col.button("✕", key=f"undislike_{rid}", help="移除這筆略過"):
                        st.session_state.session_disliked.remove(rid)
                        st.rerun()
        if st.button("🔄 重置即時回饋", use_container_width=True):
            st.session_state.session_liked = []
            st.session_state.session_disliked = []
            st.rerun()

    rec_kwargs = dict(
        user_id=selected_uid,
        method=method,
        top_k=top_k,
        exclude_seen=True,
        max_dist_km=max_dist,
        user_lat=active_lat,
        user_lon=active_lon,
        budget_level=budget_level,
        custom_cuisines=chosen_cuisines,
        meal_period=meal_period,
        occasion=occasion,
        session_liked=st.session_state.session_liked,
        session_disliked=st.session_state.session_disliked,
    )
    recs = engine.recommend(**rec_kwargs, diversify=use_mmr, mmr_lambda=mmr_lambda)

    if not recs.empty:
        avg_score = float(recs["pred_score"].mean())
        avg_dist = float(recs["distance_km"].mean())
        cuisine_count = int(recs["cuisine"].nunique())
        ild = compute_ild(recs)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("推薦筆數", f"{len(recs)} 家")
        m2.metric("平均預測分數", f"{avg_score:.2f} ★")
        m3.metric("平均距離", f"{avg_dist:.1f} km")
        m4.metric(
            "清單多樣性 ILD",
            f"{ild:.3f}",
            help="推薦清單中餐廳兩兩內容距離的平均；數值越高代表清單越多元。",
        )
        st.caption(
            f"目前排序：**{method_label}**"
            + (f"＋MMR（λ={mmr_lambda:.2f}）" if use_mmr else "（未啟用 MMR）")
            + f"｜菜系數：**{cuisine_count}** 種"
        )

        if use_mmr:
            base_recs = engine.recommend(**rec_kwargs, diversify=False)
            base_ild = compute_ild(base_recs)
            with st.expander("🔍 MMR 前後對照（純分數 vs MMR）", expanded=False):
                cmp_left, cmp_right = st.columns(2)
                with cmp_left:
                    st.markdown("**純分數排序**")
                    st.caption(
                        f"平均 {base_recs['pred_score'].mean():.2f}★｜ILD {base_ild:.3f}｜"
                        f"菜系 {base_recs['cuisine'].nunique()} 種"
                    )
                    for rank, (_, row) in enumerate(base_recs.iterrows(), start=1):
                        st.markdown(
                            f"{rank}. {row['name']}　`{row['cuisine']}`　{row['pred_score']:.2f}★"
                        )
                with cmp_right:
                    st.markdown(f"**MMR（λ={mmr_lambda:.2f}）**")
                    st.caption(
                        f"平均 {avg_score:.2f}★｜ILD {ild:.3f}｜菜系 {cuisine_count} 種"
                    )
                    for rank, (_, row) in enumerate(recs.iterrows(), start=1):
                        st.markdown(
                            f"{rank}. {row['name']}　`{row['cuisine']}`　{row['pred_score']:.2f}★"
                        )

                base_ids = set(base_recs["restaurant_id"])
                mmr_ids = set(recs["restaurant_id"])
                d1, d2, d3 = st.columns(3)
                d1.metric("ILD 變化", f"{ild - base_ild:+.3f}")
                d2.metric("共同推薦", f"{len(base_ids & mmr_ids)} 家")
                d3.metric("MMR 新增", f"{len(mmr_ids - base_ids)} 家")
                st.caption(
                    "ILD 越高代表清單越多元；MMR 通常以小幅分數下降換取更高的多樣性。"
                )

        download_cols = [
            "restaurant_id", "name", "cuisine", "district",
            "pred_score", "distance_km", "avg_cost", "price_level", "reason",
        ]
        st.download_button(
            "⬇️ 下載本次推薦清單 CSV",
            recs[download_cols].to_csv(index=False).encode("utf-8-sig"),
            file_name=f"recommendations_{selected_uid}_{method}{'_mmr' if use_mmr else ''}.csv",
            mime="text/csv",
            use_container_width=True,
        )

    col_map, col_list = st.columns([1.35, 1])

    with col_map:
        st.subheader("🗺️ 推薦餐廳地理分佈")
        st.caption(
            f"點擊地圖任意處即可移動目前位置｜📍 目前位置：**{active_lat:.4f}, {active_lon:.4f}**（{loc_source}）"
        )
        st.caption("🔵 目前位置　🔴 Top-1 推薦　🟠 其他推薦　⭕ 最大搜尋距離")
        m = folium.Map(location=[active_lat, active_lon], zoom_start=13, tiles="OpenStreetMap")
        folium.Marker(
            [active_lat, active_lon],
            popup=f"使用者目前位置 ({loc_source})",
            tooltip="📍 您的目前位置",
            icon=folium.Icon(color="blue", icon="user", prefix="fa"),
        ).add_to(m)

        folium.Circle(
            [active_lat, active_lon],
            radius=max_dist * 1000,
            color="#3498db",
            fill=True,
            fill_opacity=0.08,
        ).add_to(m)

        if not recs.empty:
            for idx, row in recs.iterrows():
                popup_html = (
                    f"<b>#{idx+1} {row['name']}</b><br>"
                    f"菜系: {row['cuisine']} | 均消: ${row['avg_cost']}<br>"
                    f"時段: {row['meal_periods']} | 情境: {row['occasions']}<br>"
                    f"距離: {row['distance_km']} km | 預測分數: {row['pred_score']}<br>"
                    f"<i>{row['reason']}</i>"
                )
                folium.Marker(
                    [row["lat"], row["lon"]],
                    popup=folium.Popup(popup_html, max_width=280),
                    tooltip=f"#{idx+1} {row['name']} ({row['pred_score']}★)",
                    icon=folium.Icon(color="red" if idx == 0 else "orange", icon="utensils", prefix="fa"),
                ).add_to(m)

        map_data = st_folium(m, width=None, height=480, returned_objects=["last_clicked"], key="taipei_map")
        if map_data and map_data.get("last_clicked"):
            clicked = (
                round(float(map_data["last_clicked"]["lat"]), 6),
                round(float(map_data["last_clicked"]["lng"]), 6),
            )
            if clicked != st.session_state.last_processed_click:
                st.session_state.last_processed_click = clicked
                st.session_state.map_custom_loc = clicked
                st.rerun()

        if not recs.empty:
            st.subheader("🧩 Top-K 推薦分數組成拆解")
            bd_df = recs[["name", "cf_contrib", "content_contrib", "pop_contrib", "dist_contrib", "context_contrib"]].copy()
            bd_df = bd_df.rename(
                columns={
                    "name": "餐廳名稱",
                    "cf_contrib": "協同過濾(CF)",
                    "content_contrib": "內容偏好",
                    "pop_contrib": "熱門口碑",
                    "dist_contrib": "地理距離",
                    "context_contrib": "預算/時段/情境",
                }
            ).set_index("餐廳名稱")
            st.bar_chart(bd_df)

    with col_list:
        st.subheader(f"🏆 Top-{top_k} 推薦清單")
        if recs.empty:
            st.warning("在目前距離限制內找不到符合條件的餐廳，請嘗試放寬「最大搜尋距離」或重置即時回饋。")
        elif view_mode == "精簡表格":
            table_df = recs[
                ["name", "cuisine", "district", "pred_score", "distance_km", "avg_cost", "reason"]
            ].copy()
            table_df.insert(0, "排名", range(1, len(table_df) + 1))
            table_df.columns = ["排名", "餐廳", "菜系", "行政區", "預測分數", "距離", "均消", "推薦理由"]
            st.dataframe(
                table_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "預測分數": st.column_config.ProgressColumn(
                        "預測分數", min_value=0.0, max_value=5.0, format="%.2f ★"
                    ),
                    "距離": st.column_config.NumberColumn("距離", format="%.1f km"),
                    "均消": st.column_config.NumberColumn("均消", format="NT$%d"),
                },
            )
            st.caption("切換側邊欄「結果呈現 → 卡片」可查看分數進度條、推薦理由與 👍/👎 按鈕。")
        else:
            for idx, row in recs.iterrows():
                rid = row["restaurant_id"]
                is_liked = rid in st.session_state.session_liked
                with st.container(border=True):
                    header_col, btn_like_col, btn_dislike_col = st.columns([3.2, 0.9, 0.9])
                    with header_col:
                        like_badge = " ❤️" if is_liked else ""
                        st.markdown(f"**#{idx+1} {row['name']}{like_badge}**　`{row['cuisine']}` · `{row['district']}`")
                    with btn_like_col:
                        if st.button("👍", key=f"like_{rid}_{idx}", help="喜歡這家，提升相似風格權重"):
                            if rid not in st.session_state.session_liked:
                                st.session_state.session_liked.append(rid)
                            st.rerun()
                    with btn_dislike_col:
                        if st.button("👎", key=f"dislike_{rid}_{idx}", help="不感興趣，移除並降低相似風格"):
                            if rid not in st.session_state.session_disliked:
                                st.session_state.session_disliked.append(rid)
                            if rid in st.session_state.session_liked:
                                st.session_state.session_liked.remove(rid)
                            st.rerun()

                    st.progress(
                        min(max(row["pred_score"] / 5.0, 0.0), 1.0),
                        text=f"預測分數 {row['pred_score']:.2f} / 5.0",
                    )
                    st.markdown(
                        f"均消：**NT${row['avg_cost']}**　|　距離：**{row['distance_km']} km**　|　"
                        f"價位：**{'$' * int(row['price_level'])}**"
                    )
                    st.caption(
                        f"💡 推薦理由：{row['reason']}\n\n"
                        f"🕒 時段：{row['meal_periods']}　|　🎯 情境：{row['occasions']}　|　🏷️ {row['tags']}"
                    )
                    st.caption(
                        f"分數組成：CF `{row['cf_contrib']:+.2f}` · 內容 `{row['content_contrib']:+.2f}` · "
                        f"口碑 `{row['pop_contrib']:+.2f}` · 距離 `{row['dist_contrib']:+.2f}` · "
                        f"情境 `{row['context_contrib']:+.2f}`"
                    )

        if not recs.empty:
            with st.expander("📋 複製推薦清單（純文字）"):
                st.code(
                    "\n".join(
                        f"{i}. {row['name']}（{row['cuisine']}，{row['pred_score']:.2f}★，{row['distance_km']} km）"
                        for i, (_, row) in enumerate(recs.iterrows(), start=1)
                    ),
                    language=None,
                )

    with st.expander("📐 推薦分數怎麼算？"):
        st.markdown(
            """
            **Hybrid 基礎分數** =
            `w_svd × SVD + w_knn × Item-KNN + w_cb × Content + w_pop × Popularity`

            權重依歷史互動數 `n_hist` 動態調整：`α = min(1, n_hist / 15)`。
            新使用者以 Content + Popularity 為主，互動越多越偏向 SVD + Item-KNN。

            最後再加上：

            - **地理距離**：`0.45 / (1 + (d / 2.5)²)`
            - **預算、時段、情境**：命中加分，不符合扣分
            - **即時回饋**：👍 提升相似餐廳，👎 降低相似餐廳並排除

            啟用 **MMR** 時，會在分數相近的候選中，優先選擇與已選餐廳內容差異較大的結果；
            `λ` 越低，多樣性越強。
            """
        )

with tab2:
    st.subheader("📊 五種演算法離線評估比較 (Time-based 80/20 Split)")
    st.caption("以下結果由 `evaluate_models.py` 產生，存放於 `outputs/`；與上方即時 Demo 的推薦結果分開呈現。")
    summary_path = os.path.join(OUT_DIR, "metrics_summary.csv")
    chart_path = os.path.join(OUT_DIR, "model_comparison.png")

    if os.path.exists(summary_path):
        df_metrics = pd.read_csv(summary_path)
        st.dataframe(df_metrics, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ 下載模型比較 CSV",
            df_metrics.to_csv(index=False).encode("utf-8-sig"),
            file_name="model_comparison_metrics.csv",
            mime="text/csv",
        )
    else:
        st.info("尚未找到評估數據，請先執行 `python evaluate_models.py`。")

    if os.path.exists(chart_path):
        st.image(chart_path, caption="五種推薦模型於預測誤差、排序品質、覆蓋率與多樣性之比較", use_container_width=True)

    st.divider()
    st.subheader("🔬 Hybrid Context-Aware 消融實驗 (Ablation Study)")
    ablation_path = os.path.join(OUT_DIR, "ablation_summary.csv")
    ablation_chart_path = os.path.join(OUT_DIR, "ablation_comparison.png")

    if os.path.exists(ablation_path):
        df_ablation = pd.read_csv(ablation_path)
        st.dataframe(df_ablation, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ 下載消融實驗 CSV",
            df_ablation.to_csv(index=False).encode("utf-8-sig"),
            file_name="ablation_summary.csv",
            mime="text/csv",
        )
    else:
        st.info("尚未找到消融實驗數據，請先執行 `python evaluate_models.py`。")
    if os.path.exists(ablation_chart_path):
        st.image(ablation_chart_path, caption="移除不同情境模組對推薦排序表現的影響", use_container_width=True)

with tab3:
    st.subheader("🗂️ 資料集基本統計")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("餐廳總數", len(restaurants_df))
    c2.metric("使用者總數", len(users_df))
    c3.metric("評分互動數", len(ratings_df))
    sparsity = 1 - len(ratings_df) / (len(users_df) * len(restaurants_df))
    c4.metric("評分矩陣稀疏度", f"{sparsity:.1%}")

    col_a, col_b = st.columns(2)
    with col_a:
        st.write("**各菜系餐廳數量分佈**")
        st.bar_chart(restaurants_df["cuisine"].value_counts())
    with col_b:
        st.write("**評分星等分佈 (1~5分)**")
        st.bar_chart(ratings_df["rating"].value_counts().sort_index())

    if "meal_period" in ratings_df.columns and "occasion" in ratings_df.columns:
        col_c, col_d = st.columns(2)
        with col_c:
            st.write("**用餐時段互動分佈**")
            st.bar_chart(ratings_df["meal_period"].value_counts())
        with col_d:
            st.write("**用餐情境互動分佈**")
            st.bar_chart(ratings_df["occasion"].value_counts())

    st.divider()
    st.subheader("📋 餐廳資料預覽")
    st.caption("以下為前 20 筆餐廳資料，完整資料請參閱 `data/restaurants.csv`。")
    st.dataframe(restaurants_df.head(20), use_container_width=True, hide_index=True)
