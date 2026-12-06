import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD


def haversine_km(lat1, lon1, lat2, lon2):
    """計算兩組經緯度間的球面距離 (公里)"""
    r = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


class RestaurantRecommenderEngine:
    """
    封裝五種推薦演算法與情境感知混合引擎：
    1. Popularity (貝葉斯平均熱門度)
    2. Content-Based (菜系 + 標籤 + 時段 + 情境 + 價位 TF-IDF)
    3. Item-KNN (基於物品的協同過濾)
    4. SVD (矩陣分解協同過濾)
    5. Hybrid Context-Aware (動態冷啟動權重 + CF + Content + 地理距離 + 預算 + 時段/情境)
    """

    def __init__(self, restaurants_df: pd.DataFrame, users_df: pd.DataFrame, ratings_df: pd.DataFrame):
        self.restaurants = restaurants_df.copy().reset_index(drop=True)
        self.users = users_df.copy().reset_index(drop=True)
        self.ratings = ratings_df.copy().reset_index(drop=True)

        self.user_ids = sorted(self.users["user_id"].unique())
        self.rest_ids = sorted(self.restaurants["restaurant_id"].unique())
        self.u2idx = {u: i for i, u in enumerate(self.user_ids)}
        self.r2idx = {r: i for i, r in enumerate(self.rest_ids)}

        self.rest_lookup = self.restaurants.set_index("restaurant_id")
        self.user_lookup = self.users.set_index("user_id")
        self.rest_records = self.restaurants.to_dict("records")
        self.rest_by_id = {r["restaurant_id"]: r for r in self.rest_records}
        self.user_by_id = self.user_lookup.to_dict("index")

        self.user_seen_map = (
            self.ratings.groupby("user_id")["restaurant_id"].apply(set).to_dict()
            if len(self.ratings) > 0
            else {}
        )
        self.user_rating_counts = (
            self.ratings.groupby("user_id")["restaurant_id"].count().to_dict()
            if len(self.ratings) > 0
            else {}
        )
        self.user_liked_map = (
            self.ratings[self.ratings["rating"] >= 4]
            .sort_values("rating", ascending=False)
            .groupby("user_id")["restaurant_id"]
            .apply(list)
            .to_dict()
            if len(self.ratings) > 0
            else {}
        )

        self._fit_popularity()
        self._fit_content_based()
        self._fit_collaborative_models()

    def _fit_popularity(self):
        """計算貝葉斯平均分數: (v/(v+m))*R + (m/(v+m))*C"""
        stats = self.ratings.groupby("restaurant_id")["rating"].agg(["count", "mean"])
        c_mean = float(self.ratings["rating"].mean()) if len(self.ratings) > 0 else 3.5
        m = 5.0
        bayes = {}
        for rid in self.rest_ids:
            if rid in stats.index:
                v = stats.loc[rid, "count"]
                r_mean = stats.loc[rid, "mean"]
                bayes[rid] = float((v / (v + m)) * r_mean + (m / (v + m)) * c_mean)
            else:
                bayes[rid] = c_mean
        self.pop_scores = bayes
        self.global_mean = c_mean
        self.rest_stats = stats.to_dict("index")

    def _fit_content_based(self):
        """建立餐廳特徵矩陣 (菜系 + 標籤 + 時段 + 情境 + 價位)，並計算 User-Item 內容相似度"""
        docs = []
        for rid in self.rest_ids:
            row = self.rest_lookup.loc[rid]
            tags = str(row.get("tags", "")).replace(",", " ")
            meals = str(row.get("meal_periods", "")).replace(",", " ")
            occasions = str(row.get("occasions", "")).replace(",", " ")
            price_tok = f"price_{row['price_level']}"
            docs.append(f"{row['cuisine']} {row['cuisine']} {tags} {meals} {occasions} {price_tok}")

        self.vectorizer = TfidfVectorizer()
        self.item_tfidf = self.vectorizer.fit_transform(docs)
        self.item_sim_matrix = cosine_similarity(self.item_tfidf)

        n_u, n_r = len(self.user_ids), len(self.rest_ids)
        weight_mat = np.zeros((n_u, n_r), dtype=float)
        for _, row in self.ratings.iterrows():
            u, r = row["user_id"], row["restaurant_id"]
            if u in self.u2idx and r in self.r2idx:
                weight_mat[self.u2idx[u], self.r2idx[r]] = max(row["rating"] - 2.5, 0.2)

        row_sums = weight_mat.sum(axis=1, keepdims=True)
        sim_scores = np.divide(
            weight_mat @ self.item_sim_matrix,
            row_sums,
            out=np.full((n_u, n_r), (self.global_mean - 2.8) / 2.2),
            where=row_sums > 0,
        )
        self.content_pred_matrix = np.clip(2.8 + 2.2 * sim_scores, 1.0, 5.0)

    def _fit_collaborative_models(self, n_components=16, knn_k=20):
        """同時訓練 Item-KNN 與 TruncatedSVD 協同過濾矩陣"""
        n_u, n_r = len(self.user_ids), len(self.rest_ids)
        mat = np.zeros((n_u, n_r), dtype=float)
        mask = np.zeros((n_u, n_r), dtype=bool)

        for _, row in self.ratings.iterrows():
            u, r = row["user_id"], row["restaurant_id"]
            if u in self.u2idx and r in self.r2idx:
                mat[self.u2idx[u], self.r2idx[r]] = row["rating"]
                mask[self.u2idx[u], self.r2idx[r]] = True

        user_means = np.full(n_u, self.global_mean)
        for i in range(n_u):
            if mask[i].any():
                user_means[i] = mat[i, mask[i]].mean()

        centered = np.zeros_like(mat)
        for i in range(n_u):
            centered[i, mask[i]] = mat[i, mask[i]] - user_means[i]

        # 1. TruncatedSVD
        k_svd = min(n_components, min(n_u, n_r) - 1)
        svd = TruncatedSVD(n_components=k_svd, random_state=42)
        u_factors = svd.fit_transform(centered)
        vt_factors = svd.components_
        svd_pred = np.dot(u_factors, vt_factors) + user_means[:, np.newaxis]
        self.svd_pred_matrix = np.clip(svd_pred, 1.0, 5.0)

        # 2. Item-KNN (基於去中心化評分的餘弦相似度)
        item_cf_sim = cosine_similarity(centered.T)
        np.fill_diagonal(item_cf_sim, 0.0)
        # 僅保留正向相似的 Top-K 鄰居
        item_cf_sim = np.maximum(item_cf_sim, 0.0)
        if knn_k < n_r:
            top_idx = np.argpartition(item_cf_sim, -knn_k, axis=1)[:, :-knn_k]
            rows_idx = np.arange(n_r)[:, None]
            item_cf_sim[rows_idx, top_idx] = 0.0

        denom = np.abs(centered @ item_cf_sim.T)
        # 用使用者已評分遮罩計算加權分母
        sim_weight_sum = (mask.astype(float) @ item_cf_sim.T)
        knn_delta = np.divide(
            centered @ item_cf_sim.T,
            sim_weight_sum,
            out=np.zeros((n_u, n_r), dtype=float),
            where=sim_weight_sum > 1e-6,
        )
        self.knn_pred_matrix = np.clip(user_means[:, np.newaxis] + knn_delta, 1.0, 5.0)
        self.seen_mask = mask

    def _content_user_score(self, user_id: str, rid: str, custom_cuisines=None) -> float:
        """計算單一使用者對特定餐廳的內容相似度 (轉為 1~5 分制)"""
        if user_id in self.u2idx:
            return float(self.content_pred_matrix[self.u2idx[user_id], self.r2idx[rid]])

        if custom_cuisines:
            row = self.rest_lookup.loc[rid]
            return 4.5 if row["cuisine"] in custom_cuisines else 3.0
        return self.global_mean

    def _resolve_user_context(
        self,
        user_id: str,
        user_lat: float = None,
        user_lon: float = None,
        budget_level: int = None,
        meal_period: str = None,
        occasion: str = None,
    ):
        u_row = self.user_by_id.get(user_id)

        if user_lat is None or user_lon is None:
            if u_row is not None:
                user_lat, user_lon = float(u_row["home_lat"]), float(u_row["home_lon"])
            else:
                user_lat, user_lon = 25.0330, 121.5654

        if budget_level is None:
            budget_level = int(u_row["budget_level"]) if u_row is not None else 2

        if meal_period is None and u_row is not None and "preferred_meal_period" in u_row:
            meal_period = str(u_row["preferred_meal_period"])

        if occasion is None and u_row is not None and "preferred_occasion" in u_row:
            occasion = str(u_row["preferred_occasion"])

        return user_lat, user_lon, budget_level, meal_period, occasion

    def _dynamic_hybrid_weights(self, user_id: str):
        """根據使用者歷史互動次數動態調整協同過濾與內容模型權重 (冷啟動平滑過渡)"""
        n_hist = self.user_rating_counts.get(user_id, 0)
        alpha = min(1.0, n_hist / 15.0)
        w_svd = 0.40 * alpha
        w_knn = 0.15 * alpha
        w_cb = 0.70 - 0.40 * alpha
        w_pop = 0.30 - 0.15 * alpha
        return w_svd, w_knn, w_cb, w_pop

    def predict_score_breakdown(
        self,
        user_id: str,
        restaurant_id: str,
        method: str = "hybrid",
        user_lat: float = None,
        user_lon: float = None,
        budget_level: int = None,
        custom_cuisines=None,
        meal_period: str = None,
        occasion: str = None,
        session_liked: list = None,
        session_disliked: list = None,
        use_distance: bool = True,
        use_budget: bool = True,
        use_context: bool = True,
    ) -> dict:
        """預測評分並回傳各組成因子拆解（供離線評估與前端視覺化使用）"""
        if restaurant_id not in self.r2idx:
            return {
                "pred_score": self.global_mean,
                "cf_contrib": 0.0,
                "content_contrib": 0.0,
                "pop_contrib": self.global_mean,
                "dist_contrib": 0.0,
                "context_contrib": 0.0,
            }

        r_idx = self.r2idx[restaurant_id]
        pop_s = self.pop_scores.get(restaurant_id, self.global_mean)
        if method == "popularity":
            return {
                "pred_score": pop_s,
                "cf_contrib": 0.0,
                "content_contrib": 0.0,
                "pop_contrib": pop_s,
                "dist_contrib": 0.0,
                "context_contrib": 0.0,
            }

        cb_s = self._content_user_score(user_id, restaurant_id, custom_cuisines=custom_cuisines)
        if method == "content":
            return {
                "pred_score": cb_s,
                "cf_contrib": 0.0,
                "content_contrib": cb_s,
                "pop_contrib": 0.0,
                "dist_contrib": 0.0,
                "context_contrib": 0.0,
            }

        if user_id in self.u2idx:
            u_idx = self.u2idx[user_id]
            svd_s = float(self.svd_pred_matrix[u_idx, r_idx])
            knn_s = float(self.knn_pred_matrix[u_idx, r_idx])
        else:
            svd_s = pop_s
            knn_s = pop_s

        if method == "svd":
            return {
                "pred_score": svd_s,
                "cf_contrib": svd_s,
                "content_contrib": 0.0,
                "pop_contrib": 0.0,
                "dist_contrib": 0.0,
                "context_contrib": 0.0,
            }

        if method == "item_knn":
            return {
                "pred_score": knn_s,
                "cf_contrib": knn_s,
                "content_contrib": 0.0,
                "pop_contrib": 0.0,
                "dist_contrib": 0.0,
                "context_contrib": 0.0,
            }

        # Hybrid Context-Aware
        r_row = self.rest_by_id[restaurant_id]
        user_lat, user_lon, budget_level, meal_period, occasion = self._resolve_user_context(
            user_id, user_lat, user_lon, budget_level, meal_period, occasion
        )

        w_svd, w_knn, w_cb, w_pop = self._dynamic_hybrid_weights(user_id)
        cf_contrib = w_svd * svd_s + w_knn * knn_s
        content_contrib = w_cb * cb_s
        pop_contrib = w_pop * pop_s

        dist_contrib = 0.0
        if use_distance:
            dist_km = haversine_km(user_lat, user_lon, r_row["lat"], r_row["lon"])
            # 近距離高原、遠距離快速衰減的平滑函數
            dist_contrib = 0.45 / (1.0 + (dist_km / 2.5) ** 2)

        context_contrib = 0.0
        if use_budget:
            budget_diff = r_row["price_level"] - budget_level
            if budget_diff <= 0:
                context_contrib += 0.08
            elif budget_diff == 1:
                context_contrib -= 0.08
            else:
                context_contrib -= 0.40 * (budget_diff - 1)

        if use_context:
            if meal_period and "meal_periods" in r_row:
                r_meals = set(str(r_row["meal_periods"]).split(","))
                context_contrib += 0.14 if meal_period in r_meals else -0.10
            if occasion and "occasions" in r_row:
                r_occasions = set(str(r_row["occasions"]).split(","))
                context_contrib += 0.12 if occasion in r_occasions else -0.08

        if custom_cuisines and r_row["cuisine"] in custom_cuisines:
            context_contrib += 0.25

        # 即時互動回饋 (Session Like / Dislike)
        if session_liked:
            sims = [
                float(self.item_sim_matrix[r_idx, self.r2idx[lid]])
                for lid in session_liked
                if lid in self.r2idx and lid != restaurant_id
            ]
            if sims:
                context_contrib += 0.40 * max(sims)
            if restaurant_id in session_liked:
                context_contrib += 0.25

        if session_disliked:
            sims = [
                float(self.item_sim_matrix[r_idx, self.r2idx[did]])
                for did in session_disliked
                if did in self.r2idx
            ]
            if sims:
                context_contrib -= 0.45 * max(sims)
            if restaurant_id in session_disliked:
                context_contrib -= 1.50

        final_score = float(np.clip(cf_contrib + content_contrib + pop_contrib + dist_contrib + context_contrib, 1.0, 4.98))
        return {
            "pred_score": final_score,
            "cf_contrib": round(cf_contrib, 3),
            "content_contrib": round(content_contrib, 3),
            "pop_contrib": round(pop_contrib, 3),
            "dist_contrib": round(dist_contrib, 3),
            "context_contrib": round(context_contrib, 3),
        }

    def predict_score(self, user_id: str, restaurant_id: str, method: str = "hybrid", **kwargs) -> float:
        """預測使用者對某家餐廳的分數"""
        return self.predict_score_breakdown(user_id, restaurant_id, method=method, **kwargs)["pred_score"]

    def _build_explanation(
        self,
        user_id: str,
        r: dict,
        dist_km: float,
        budget_level: int,
        user_pref_cuisines: set,
        user_pref_tags: set,
        method: str,
        meal_period: str = None,
        occasion: str = None,
        session_liked: list = None,
        breakdown: dict = None,
    ) -> str:
        """依據各因子實際貢獻度排序，產生個人化與冷啟動友善之推薦理由"""
        rid = r["restaurant_id"]
        is_cold_start = user_id not in self.u2idx
        dist_c = float(breakdown.get("dist_contrib", 0.0)) if breakdown else 0.0
        scored_reasons = []

        # 1. 即時互動回饋或歷史高分相似餐廳關聯
        anchor_rids = self.user_liked_map.get(user_id, [])
        if method == "hybrid":
            anchor_rids = list(session_liked or []) + anchor_rids
        if method in ("hybrid", "content", "svd", "item_knn") and anchor_rids and rid in self.r2idx:
            r_idx = self.r2idx[rid]
            best_sim, best_hist_name = 0.0, None
            for h_rid in anchor_rids[:8]:
                if h_rid in self.r2idx and h_rid != rid:
                    sim = float(self.item_sim_matrix[r_idx, self.r2idx[h_rid]])
                    if sim > best_sim:
                        best_sim = sim
                        best_hist_name = self.rest_by_id[h_rid]["name"]
            if best_sim >= 0.42 and best_hist_name:
                scored_reasons.append((0.40 + 0.50 * best_sim, f"與您喜愛的「{best_hist_name}」風格相近"))

        # 2. 時段與情境契合
        if method == "hybrid" and meal_period and "meal_periods" in r:
            if meal_period in str(r["meal_periods"]).split(","):
                if occasion and "occasions" in r and occasion in str(r["occasions"]).split(","):
                    scored_reasons.append((0.60, f"適合【{meal_period}】時段與【{occasion}】情境"))
                else:
                    scored_reasons.append((0.45, f"適合【{meal_period}】時段前往"))

        # 3. 菜系或標籤亮點
        r_tags = set(str(r["tags"]).split(","))
        matched_tags = sorted(user_pref_tags & r_tags)
        if method in ("hybrid", "content") and r["cuisine"] in user_pref_cuisines:
            if matched_tags:
                scored_reasons.append((0.55, f"符合偏好【{r['cuisine']}】且具「{matched_tags[0]}」特色"))
            else:
                p_cuisine = 0.58 if is_cold_start else 0.44
                scored_reasons.append((p_cuisine, f"命中偏好菜系【{r['cuisine']}】"))
        elif method in ("hybrid", "content") and matched_tags:
            scored_reasons.append((0.36, f"符合您喜愛的「{matched_tags[0]}」風格"))

        # 4. 地理距離優勢（結合實際距離貢獻度）
        if method == "hybrid" and dist_km <= 1.2:
            scored_reasons.append((max(0.46, dist_c + 0.15), f"就在附近（僅 {dist_km:.1f} km）"))
        elif method == "hybrid" and dist_km <= 2.5:
            scored_reasons.append((max(0.32, dist_c + 0.05), f"距離適中（{dist_km:.1f} km）"))

        # 5. 社群口碑與高 CP 值
        if method in ("hybrid", "popularity"):
            stat = self.rest_stats.get(rid)
            if stat and stat["mean"] >= 3.85 and stat["count"] >= 18:
                p_pop = 0.52 if is_cold_start else 0.38
                scored_reasons.append((p_pop, f"高口碑名店（均分 {stat['mean']:.1f}★ / {int(stat['count'])} 則評價）"))
        if method == "hybrid" and r["price_level"] < budget_level:
            scored_reasons.append((0.34, f"低於預算、高 CP 值（均消 ${r['avg_cost']}）"))

        if not scored_reasons:
            if is_cold_start:
                scored_reasons.append((0.30, "符合目前篩選條件之精選探索"))
            elif method in ("svd", "item_knn"):
                scored_reasons.append((0.30, "相似口味族群高度推薦"))
            elif method == "popularity":
                scored_reasons.append((0.30, "全體食客綜合口碑前段班"))
            else:
                scored_reasons.append((0.30, "綜合評價與情境契合度佳"))

        scored_reasons.sort(key=lambda x: x[0], reverse=True)
        return "；".join(r_txt for _, r_txt in scored_reasons[:3])

    def _mmr_rerank(self, candidates: pd.DataFrame, top_k: int, mmr_lambda: float = 0.75) -> pd.DataFrame:
        """以 MMR (Maximal Marginal Relevance) 進行多樣性重排。

        以 lambda 平衡「預測分數」與「與已選餐廳的內容相似度」：
        MMR = argmax_i [ lambda * relevance(i) - (1-lambda) * max_sim(i, selected) ]
        """
        if candidates.empty or top_k <= 0:
            return candidates.head(max(top_k, 0))

        # 先取分數較高的候選池，再從中做 MMR，避免在長尾餐廳上過度發散
        pool_size = max(top_k * 10, 50)
        pool = candidates.head(pool_size).reset_index(drop=True)
        if len(pool) <= top_k:
            return pool

        scores = pool["pred_score"].to_numpy(dtype=float)
        score_min, score_max = float(scores.min()), float(scores.max())
        if score_max - score_min > 1e-12:
            relevance = (scores - score_min) / (score_max - score_min)
        else:
            relevance = np.ones_like(scores)

        pool_ids = pool["restaurant_id"].tolist()
        pool_idx = [self.r2idx[rid] for rid in pool_ids]
        sim_matrix = self.item_sim_matrix[np.ix_(pool_idx, pool_idx)]

        lam = float(np.clip(mmr_lambda, 0.0, 1.0))
        selected = [int(np.argmax(relevance))]
        remaining = set(range(len(pool))) - set(selected)

        while len(selected) < top_k and remaining:
            best_idx, best_value = None, -np.inf
            for i in remaining:
                max_sim = float(np.max(sim_matrix[i, selected]))
                value = lam * float(relevance[i]) - (1.0 - lam) * max_sim
                if value > best_value:
                    best_value, best_idx = value, i
            selected.append(best_idx)
            remaining.remove(best_idx)

        return pool.iloc[selected].reset_index(drop=True)

    def recommend(
        self,
        user_id: str,
        method: str = "hybrid",
        top_k: int = 5,
        exclude_seen: bool = True,
        max_dist_km: float = None,
        user_lat: float = None,
        user_lon: float = None,
        budget_level: int = None,
        custom_cuisines=None,
        meal_period: str = None,
        occasion: str = None,
        session_liked: list = None,
        session_disliked: list = None,
        use_distance: bool = True,
        use_budget: bool = True,
        use_context: bool = True,
        include_explanations: bool = True,
        diversify: bool = False,
        mmr_lambda: float = 0.75,
    ) -> pd.DataFrame:
        """產生 Top-K 推薦清單、分數組成拆解與推薦理由"""
        seen_rids = set(self.user_seen_map.get(user_id, set())) if exclude_seen else set()
        if session_disliked:
            seen_rids.update(session_disliked)

        user_lat, user_lon, budget_level, meal_period, occasion = self._resolve_user_context(
            user_id, user_lat, user_lon, budget_level, meal_period, occasion
        )

        user_pref_cuisines = set()
        user_pref_tags = set()
        u_info = self.user_by_id.get(user_id)
        if custom_cuisines:
            user_pref_cuisines = set(custom_cuisines)
        elif u_info is not None:
            user_pref_cuisines = set(str(u_info["preferred_cuisines"]).split(","))
        if u_info is not None:
            user_pref_tags = set(str(u_info["preferred_tags"]).split(","))

        candidates = []
        for r in self.rest_records:
            rid = r["restaurant_id"]
            if rid in seen_rids:
                continue
            dist_km = haversine_km(user_lat, user_lon, r["lat"], r["lon"])
            if max_dist_km is not None and dist_km > max_dist_km:
                continue

            bd = self.predict_score_breakdown(
                user_id=user_id,
                restaurant_id=rid,
                method=method,
                user_lat=user_lat,
                user_lon=user_lon,
                budget_level=budget_level,
                custom_cuisines=custom_cuisines,
                meal_period=meal_period,
                occasion=occasion,
                session_liked=session_liked,
                session_disliked=session_disliked,
                use_distance=use_distance,
                use_budget=use_budget,
                use_context=use_context,
            )

            candidates.append({
                "restaurant_id": rid,
                "name": r["name"],
                "cuisine": r["cuisine"],
                "district": r["district"],
                "price_level": r["price_level"],
                "avg_cost": r["avg_cost"],
                "tags": r["tags"],
                "meal_periods": r.get("meal_periods", ""),
                "occasions": r.get("occasions", ""),
                "lat": r["lat"],
                "lon": r["lon"],
                "distance_km": round(dist_km, 2),
                "pred_score": round(bd["pred_score"], 3),
                "cf_contrib": bd["cf_contrib"],
                "content_contrib": bd["content_contrib"],
                "pop_contrib": bd["pop_contrib"],
                "dist_contrib": bd["dist_contrib"],
                "context_contrib": bd["context_contrib"],
                "_dist_raw": dist_km,
            })

        if not candidates:
            return pd.DataFrame()

        df_all = (
            pd.DataFrame(candidates)
            .sort_values("pred_score", ascending=False)
            .reset_index(drop=True)
        )

        if diversify:
            df_out = self._mmr_rerank(df_all, top_k, mmr_lambda)
        else:
            df_out = df_all.head(top_k).reset_index(drop=True)

        if include_explanations:
            df_out["reason"] = [
                self._build_explanation(
                    user_id=user_id,
                    r=self.rest_by_id[row["restaurant_id"]],
                    dist_km=row["_dist_raw"],
                    budget_level=budget_level,
                    user_pref_cuisines=user_pref_cuisines,
                    user_pref_tags=user_pref_tags,
                    method=method,
                    meal_period=meal_period,
                    occasion=occasion,
                    session_liked=session_liked,
                    breakdown=row.to_dict(),
                )
                for _, row in df_out.iterrows()
            ]
        else:
            df_out["reason"] = ""

        return df_out.drop(columns=["_dist_raw"])
