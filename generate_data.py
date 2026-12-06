import os
import sqlite3
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# 固定隨機種子，確保每次產生的資料與實驗結果一致
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA_DIR, exist_ok=True)

# 台北主要區域中心點 (名稱, 緯度, 經度)
TAIPEI_DISTRICTS = [
    ("大安區", 25.0260, 121.5436),
    ("信義區", 25.0330, 121.5654),
    ("中山區", 25.0636, 121.5335),
    ("中正區", 25.0324, 121.5183),
    ("松山區", 25.0497, 121.5772),
    ("萬華區", 25.0349, 121.4997),
]

CUISINES = [
    "日式料理", "義式餐廳", "台式小吃", "火鍋",
    "美式漢堡", "泰式料理", "早午餐", "韓式烤肉"
]

CUISINE_PREFIXES = {
    "日式料理": ["一蘭", "藏壽司", "居酒屋", "旬味", "築地", "極上", "神戶", "京都", "銀座", "大阪"],
    "義式餐廳": ["米蘭", "托斯卡尼", "羅馬", "威尼斯", "慢食", "義享", "手工麵", "小餐館", "拿坡里", "佛羅倫斯"],
    "台式小吃": ["阿婆", "古早味", "老街", "府城", "巷口", "傳香", "大稻埕", "滷香", "艋舺", "寶島"],
    "火鍋": ["聚", "老四川", "石二", "湯棧", "鼎王", "暖心", "極鮮", "麻辣", "青花驕", "築間"],
    "美式漢堡": ["紐約", "布魯克林", "大口", "美式", "炭烤", "霸氣", "街頭", "自由", "德州", "芝加哥"],
    "泰式料理": ["瓦城", "曼谷", "清邁", "酸辣", "泰味", "象島", "南洋", "香茅", "湄南", "芭達雅"],
    "早午餐": ["日安", "晨光", "慢活", "森林", "微風", "吐司", "咖啡", "陽台", "蒔光", "暖陽"],
    "韓式烤肉": ["首爾", "釜山", "韓食", "歐巴", "銅盤", "大邱", "烤肉", "泡菜", "弘大", "明洞"],
}

CUISINE_SUFFIXES = {
    "日式料理": ["拉麵", "壽司屋", "定食", "丼飯", "串燒", "割烹"],
    "義式餐廳": ["義大利麵", "窯烤披薩", "燉飯屋", "餐酒館", "廚房", "小館"],
    "台式小吃": ["牛肉麵", "滷肉飯", "麵線", "熱炒", "小館", "米糕"],
    "火鍋": ["涮涮鍋", "麻辣鍋", "石頭鍋", "昆布鍋", "鍋物", "壽喜燒"],
    "美式漢堡": ["漢堡店", "牛排館", "炸雞", "美式餐廳", "餐車", "小酒館"],
    "泰式料理": ["泰式小館", "打拋豬", "月亮蝦餅", "酸辣湯", "南洋館", "泰廚"],
    "早午餐": ["Brunch", "咖啡廳", "早午餐", "吐司坊", "輕食館", "烘焙坊"],
    "韓式烤肉": ["韓式烤肉", "部隊鍋", "石鍋拌飯", "炸雞", "小酒館", "韓食館"],
}

TAG_POOL = [
    "適合聚餐", "氣氛佳", "高CP值", "深夜食堂", "交通方便",
    "排隊名店", "文青風格", "親子友善", "約會首選", "一個人也適合"
]

MEAL_PERIODS = ["早午餐", "午餐", "晚餐", "宵夜"]
OCCASIONS = ["獨自", "約會", "聚餐", "親子"]

# 各菜系常見營業時段機率分布
CUISINE_MEAL_MAP = {
    "早午餐": (["早午餐", "午餐"], [0.95, 0.70]),
    "日式料理": (["午餐", "晚餐", "宵夜"], [0.75, 0.95, 0.40]),
    "義式餐廳": (["早午餐", "午餐", "晚餐"], [0.25, 0.85, 0.95]),
    "台式小吃": (["早午餐", "午餐", "晚餐", "宵夜"], [0.35, 0.90, 0.90, 0.55]),
    "火鍋": (["午餐", "晚餐", "宵夜"], [0.65, 0.95, 0.50]),
    "美式漢堡": (["早午餐", "午餐", "晚餐", "宵夜"], [0.30, 0.85, 0.90, 0.35]),
    "泰式料理": (["午餐", "晚餐"], [0.80, 0.95]),
    "韓式烤肉": (["午餐", "晚餐", "宵夜"], [0.55, 0.95, 0.45]),
}


def haversine_km(lat1, lon1, lat2, lon2):
    """計算兩組經緯度之間的球面距離 (公里)"""
    r = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def _assign_meal_periods(cuisine: str, tags_set: set) -> list:
    candidates, probs = CUISINE_MEAL_MAP[cuisine]
    selected = [m for m, p in zip(candidates, probs) if np.random.random() < p]
    if "深夜食堂" in tags_set and "宵夜" not in selected:
        selected.append("宵夜")
    if not selected:
        selected = [candidates[0]]
    # 依固定順序排列
    return [m for m in MEAL_PERIODS if m in selected]


def _assign_occasions(tags_set: set, price_level: int) -> list:
    selected = set()
    if "一個人也適合" in tags_set or price_level == 1:
        if np.random.random() < 0.85:
            selected.add("獨自")
    if "約會首選" in tags_set or "氣氛佳" in tags_set or price_level >= 3:
        if np.random.random() < 0.85:
            selected.add("約會")
    if "適合聚餐" in tags_set or price_level >= 2:
        if np.random.random() < 0.75:
            selected.add("聚餐")
    if "親子友善" in tags_set:
        selected.add("親子")

    # 隨機補充 1 個次要情境，避免過於單一
    if len(selected) < 2:
        extra = np.random.choice(OCCASIONS, size=2 - len(selected), replace=False)
        selected.update(extra)
    return [o for o in OCCASIONS if o in selected]


def generate_restaurants(n_restaurants=300):
    rows = []
    used_names = set()
    for i in range(1, n_restaurants + 1):
        cuisine = np.random.choice(CUISINES)
        district, base_lat, base_lon = TAIPEI_DISTRICTS[np.random.randint(len(TAIPEI_DISTRICTS))]

        # 產生不重複餐廳名稱
        for _ in range(30):
            prefix = np.random.choice(CUISINE_PREFIXES[cuisine])
            suffix = np.random.choice(CUISINE_SUFFIXES[cuisine])
            candidate_name = f"{prefix}{suffix}({district[:2]})"
            if candidate_name not in used_names:
                name = candidate_name
                used_names.add(name)
                break
        else:
            name = f"{cuisine}名店_{i:03d}"

        # 價位等級 1~4
        price_level = int(np.random.choice([1, 2, 3, 4], p=[0.25, 0.40, 0.25, 0.10]))
        avg_cost_map = {1: (120, 250), 2: (260, 500), 3: (550, 950), 4: (1000, 1800)}
        low, high = avg_cost_map[price_level]
        avg_cost = int(np.round(np.random.uniform(low, high) / 10) * 10)

        lat = round(base_lat + np.random.normal(0, 0.012), 6)
        lon = round(base_lon + np.random.normal(0, 0.012), 6)

        n_tags = np.random.randint(2, 5)
        tags_list = list(np.random.choice(TAG_POOL, size=n_tags, replace=False))
        tags_set = set(tags_list)

        meal_periods = _assign_meal_periods(cuisine, tags_set)
        occasions = _assign_occasions(tags_set, price_level)

        # 餐廳內在品質分數 (部分熱門名店品質高)
        base_quality = np.clip(np.random.normal(3.7, 0.55), 2.2, 4.9)

        rows.append({
            "restaurant_id": f"R{i:03d}",
            "name": name,
            "cuisine": cuisine,
            "price_level": price_level,
            "avg_cost": avg_cost,
            "district": district,
            "lat": lat,
            "lon": lon,
            "tags": ",".join(tags_list),
            "meal_periods": ",".join(meal_periods),
            "occasions": ",".join(occasions),
            "base_quality": round(float(base_quality), 2),
        })
    return pd.DataFrame(rows)


def generate_users(n_users=400):
    rows = []
    for i in range(1, n_users + 1):
        pref_cuisines = list(np.random.choice(CUISINES, size=np.random.randint(2, 4), replace=False))
        pref_tags = list(np.random.choice(TAG_POOL, size=2, replace=False))
        budget_level = int(np.random.choice([1, 2, 3, 4], p=[0.20, 0.45, 0.25, 0.10]))
        district, base_lat, base_lon = TAIPEI_DISTRICTS[np.random.randint(len(TAIPEI_DISTRICTS))]
        pref_meal = np.random.choice(MEAL_PERIODS, p=[0.18, 0.30, 0.38, 0.14])
        pref_occasion = np.random.choice(OCCASIONS, p=[0.28, 0.25, 0.32, 0.15])

        rows.append({
            "user_id": f"U{i:03d}",
            "name": f"食客_{i:03d}",
            "preferred_cuisines": ",".join(pref_cuisines),
            "preferred_tags": ",".join(pref_tags),
            "budget_level": budget_level,
            "home_district": district,
            "home_lat": round(base_lat + np.random.normal(0, 0.010), 6),
            "home_lon": round(base_lon + np.random.normal(0, 0.010), 6),
            "preferred_meal_period": pref_meal,
            "preferred_occasion": pref_occasion,
        })
    return pd.DataFrame(rows)


def generate_ratings(users_df, restaurants_df, avg_interactions=30):
    rows = []
    start_date = datetime(2026, 1, 1)

    for u_idx, u in users_df.iterrows():
        pref_cuisines = set(u["preferred_cuisines"].split(","))
        pref_tags = set(u["preferred_tags"].split(","))
        u_meal = u["preferred_meal_period"]
        u_occasion = u["preferred_occasion"]

        # 計算該使用者造訪每家餐廳的機率
        probs = []
        dists = []
        for _, r in restaurants_df.iterrows():
            dist = haversine_km(u["home_lat"], u["home_lon"], r["lat"], r["lon"])
            dists.append(dist)
            r_meals = set(r["meal_periods"].split(","))
            r_occasions = set(r["occasions"].split(","))

            w = 1.0
            if r["cuisine"] in pref_cuisines:
                w *= 3.0
            if u_meal in r_meals:
                w *= 1.8
            if u_occasion in r_occasions:
                w *= 1.6
            if abs(u["budget_level"] - r["price_level"]) <= 1:
                w *= 1.7
            w *= np.exp(-0.26 * dist)
            w *= (r["base_quality"] / 3.5)
            probs.append(w)

        probs = np.array(probs, dtype=float)
        probs = probs / probs.sum()

        # 保留約 10% 低互動用戶 (4~8 筆)，測試冷啟動動態加權效果
        if u_idx % 10 == 0:
            n_visits = int(np.random.randint(4, 9))
        else:
            n_visits = int(np.clip(np.random.poisson(avg_interactions), 15, 55))

        chosen_indices = np.random.choice(len(restaurants_df), size=n_visits, replace=False, p=probs)

        for idx in chosen_indices:
            r = restaurants_df.iloc[idx]
            dist = dists[idx]
            r_tags = set(r["tags"].split(","))
            r_meals = set(r["meal_periods"].split(","))
            r_occasions = set(r["occasions"].split(","))

            # 模擬當次用餐情境 (75% 符合常態偏好，25% 隨機其他情境)
            visit_meal = u_meal if np.random.random() < 0.75 else np.random.choice(MEAL_PERIODS)
            visit_occasion = u_occasion if np.random.random() < 0.75 else np.random.choice(OCCASIONS)

            # 真實評分 = 基礎品質 + 菜系 + 標籤 + 時段 + 情境 - 預算落差 - 距離懲罰 + 雜訊
            score = r["base_quality"]
            score += 0.70 if r["cuisine"] in pref_cuisines else -0.30
            if pref_tags & r_tags:
                score += 0.30

            score += 0.38 if visit_meal in r_meals else -0.40
            score += 0.32 if visit_occasion in r_occasions else -0.25

            budget_diff = r["price_level"] - u["budget_level"]
            if budget_diff > 1:
                score -= 0.50 * (budget_diff - 1)

            if dist > 4.0:
                score -= 0.25

            score += np.random.normal(0, 0.35)
            rating = int(np.clip(np.round(score), 1, 5))

            days_offset = int(np.random.randint(0, 300))
            ts = (start_date + timedelta(days=days_offset)).strftime("%Y-%m-%d")

            rows.append({
                "user_id": u["user_id"],
                "restaurant_id": r["restaurant_id"],
                "rating": rating,
                "meal_period": visit_meal,
                "occasion": visit_occasion,
                "timestamp": ts,
            })

    ratings_df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    return ratings_df


def save_to_sqlite(restaurants_df, users_df, ratings_df):
    db_path = os.path.join(DATA_DIR, "restaurant_rec.db")
    if os.path.exists(db_path):
        os.remove(db_path)
    conn = sqlite3.connect(db_path)
    restaurants_df.to_sql("restaurants", conn, index=False)
    users_df.to_sql("users", conn, index=False)
    ratings_df.to_sql("ratings", conn, index=False)
    conn.close()
    return db_path


def main():
    restaurants_df = generate_restaurants(300)
    users_df = generate_users(400)
    ratings_df = generate_ratings(users_df, restaurants_df, avg_interactions=30)

    # 移除內部模擬用的 base_quality 欄位避免演算法作弊
    restaurants_export = restaurants_df.drop(columns=["base_quality"])

    restaurants_export.to_csv(os.path.join(DATA_DIR, "restaurants.csv"), index=False, encoding="utf-8-sig")
    users_df.to_csv(os.path.join(DATA_DIR, "users.csv"), index=False, encoding="utf-8-sig")
    ratings_df.to_csv(os.path.join(DATA_DIR, "ratings.csv"), index=False, encoding="utf-8-sig")
    db_path = save_to_sqlite(restaurants_export, users_df, ratings_df)

    print("資料生成完成！")
    print(f"- 餐廳數量: {len(restaurants_export)}")
    print(f"- 使用者數量: {len(users_df)}")
    print(f"- 評分紀錄數量: {len(ratings_df)}")
    print(f"- 矩陣稀疏度: {1 - len(ratings_df) / (len(users_df) * len(restaurants_export)):.2%}")
    print(f"- SQLite 資料庫: {db_path}")


if __name__ == "__main__":
    main()
