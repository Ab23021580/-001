import os
import math
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
from recommenders import RestaurantRecommenderEngine

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

# 設定支援繁體中文的字型 (Windows 內建微軟正黑體)
rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False


def dcg_at_k(relevances, k):
    relevances = np.asarray(relevances, dtype=float)[:k]
    if relevances.size:
        return np.sum(relevances / np.log2(np.arange(2, relevances.size + 2)))
    return 0.0


def ndcg_at_k(recommended_ids, relevant_set, k):
    rels = [1.0 if rid in relevant_set else 0.0 for rid in recommended_ids[:k]]
    actual_dcg = dcg_at_k(rels, k)
    ideal_rels = sorted([1.0] * min(len(relevant_set), k) + [0.0] * max(0, k - len(relevant_set)), reverse=True)
    ideal_dcg = dcg_at_k(ideal_rels, k)
    return actual_dcg / ideal_dcg if ideal_dcg > 0 else 0.0


def intra_list_diversity(engine: RestaurantRecommenderEngine, rec_ids: list) -> float:
    """計算清單內多樣性 ILD@K：推薦清單兩兩餐廳的內容餘弦距離平均值"""
    indices = [engine.r2idx[rid] for rid in rec_ids if rid in engine.r2idx]
    n = len(indices)
    if n < 2:
        return 0.0
    sub_sim = engine.item_sim_matrix[np.ix_(indices, indices)]
    triu_idx = np.triu_indices(n, k=1)
    dists = 1.0 - sub_sim[triu_idx]
    return float(np.mean(dists))


def cuisine_entropy(cuisines: list) -> float:
    """計算推薦清單的菜系香農熵 (Shannon Entropy, bits)"""
    n = len(cuisines)
    if n == 0:
        return 0.0
    counts = Counter(cuisines)
    return float(-sum((c / n) * math.log2(c / n) for c in counts.values() if c > 0))


def _evaluate_configuration(
    engine: RestaurantRecommenderEngine,
    test_df: pd.DataFrame,
    test_pos: dict,
    eval_users: list,
    total_restaurants: int,
    method_key: str,
    label: str,
    **hybrid_kwargs,
) -> dict:
    """統一評估單一模型或消融設定的誤差、排序、覆蓋率與多樣性指標"""
    sq_errs, abs_errs = [], []
    for _, row in test_df.iterrows():
        kwargs = dict(hybrid_kwargs)
        if "meal_period" in row and pd.notna(row["meal_period"]):
            kwargs["meal_period"] = row["meal_period"]
        if "occasion" in row and pd.notna(row["occasion"]):
            kwargs["occasion"] = row["occasion"]
        pred = engine.predict_score(row["user_id"], row["restaurant_id"], method=method_key, **kwargs)
        err = pred - row["rating"]
        sq_errs.append(err ** 2)
        abs_errs.append(abs(err))

    rmse = float(np.sqrt(np.mean(sq_errs)))
    mae = float(np.mean(abs_errs))

    p5_list, r5_list, n5_list = [], [], []
    p10_list, r10_list, n10_list = [], [], []
    ild10_list, ent10_list = [], []
    recommended_pool = set()

    for uid in eval_users:
        rel_set = test_pos[uid]
        rec_df = engine.recommend(
            uid, method=method_key, top_k=10, exclude_seen=True, include_explanations=False, **hybrid_kwargs
        )
        rec_ids = rec_df["restaurant_id"].tolist()
        rec_cuisines = rec_df["cuisine"].tolist() if not rec_df.empty else []
        recommended_pool.update(rec_ids)

        hits_5 = len(set(rec_ids[:5]) & rel_set)
        hits_10 = len(set(rec_ids[:10]) & rel_set)

        p5_list.append(hits_5 / 5.0)
        r5_list.append(hits_5 / len(rel_set))
        n5_list.append(ndcg_at_k(rec_ids, rel_set, 5))

        p10_list.append(hits_10 / 10.0)
        r10_list.append(hits_10 / len(rel_set))
        n10_list.append(ndcg_at_k(rec_ids, rel_set, 10))

        ild10_list.append(intra_list_diversity(engine, rec_ids))
        ent10_list.append(cuisine_entropy(rec_cuisines))

    return {
        "Model": label,
        "RMSE": round(rmse, 4),
        "MAE": round(mae, 4),
        "Precision@5": round(float(np.mean(p5_list)), 4),
        "Recall@5": round(float(np.mean(r5_list)), 4),
        "NDCG@5": round(float(np.mean(n5_list)), 4),
        "Precision@10": round(float(np.mean(p10_list)), 4),
        "Recall@10": round(float(np.mean(r10_list)), 4),
        "NDCG@10": round(float(np.mean(n10_list)), 4),
        "Coverage@10": round(len(recommended_pool) / total_restaurants, 4),
        "ILD@10": round(float(np.mean(ild10_list)), 4),
        "Entropy@10": round(float(np.mean(ent10_list)), 4),
    }


def _plot_main_comparison(summary_df: pd.DataFrame):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    short_names = ["Popularity", "Content\nBased", "Item-KNN", "SVD", "Hybrid\n(本方案)"]
    colors = ["#95a5a6", "#5dade2", "#af7ac5", "#58d68d", "#e67e22"]
    x = np.arange(len(short_names))
    w = 0.35

    # 圖 1: 誤差指標
    axes[0, 0].bar(x - w / 2, summary_df["RMSE"], width=w, label="RMSE", color="#34495e")
    axes[0, 0].bar(x + w / 2, summary_df["MAE"], width=w, label="MAE", color="#7f8c8d")
    axes[0, 0].set_title("評分預測誤差 (越低越好)", fontsize=12, fontweight="bold")
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(short_names)
    axes[0, 0].legend()
    axes[0, 0].grid(axis="y", linestyle="--", alpha=0.4)

    # 圖 2: Top-10 排序品質
    axes[0, 1].bar(x - w / 2, summary_df["Recall@10"], width=w, label="Recall@10", color="#2e86c1")
    axes[0, 1].bar(x + w / 2, summary_df["NDCG@10"], width=w, label="NDCG@10", color="#e67e22")
    axes[0, 1].set_title("Top-10 推薦排序品質 (越高越好)", fontsize=12, fontweight="bold")
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(short_names)
    axes[0, 1].legend()
    axes[0, 1].grid(axis="y", linestyle="--", alpha=0.4)

    # 圖 3: 餐廳覆蓋率
    bars = axes[1, 0].bar(x, summary_df["Coverage@10"] * 100, color=colors)
    axes[1, 0].set_title("餐廳覆蓋率 Coverage@10 (%)", fontsize=12, fontweight="bold")
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(short_names)
    axes[1, 0].set_ylim(0, 108)
    axes[1, 0].grid(axis="y", linestyle="--", alpha=0.4)
    for bar in bars:
        h = bar.get_height()
        axes[1, 0].text(bar.get_x() + bar.get_width() / 2, h + 2, f"{h:.1f}%", ha="center", fontsize=9.5)

    # 圖 4: 多樣性 ILD@10 與 菜系熵 Entropy@10
    ax4 = axes[1, 1]
    ax4_twin = ax4.twinx()
    b1 = ax4.bar(x - w / 2, summary_df["ILD@10"], width=w, label="ILD@10 (內容多樣性)", color="#16a085")
    b2 = ax4_twin.bar(x + w / 2, summary_df["Entropy@10"], width=w, label="Entropy@10 (菜系熵)", color="#d35400")
    ax4.set_title("推薦清單多樣性 (越高代表越多樣)", fontsize=12, fontweight="bold")
    ax4.set_xticks(x)
    ax4.set_xticklabels(short_names)
    ax4.set_ylim(0, 1.05)
    ax4.grid(axis="y", linestyle="--", alpha=0.4)
    lines = [b1, b2]
    labels = [l.get_label() for l in lines]
    ax4.legend(lines, labels, loc="upper left")

    plt.tight_layout()
    chart_path = os.path.join(OUT_DIR, "model_comparison.png")
    plt.savefig(chart_path, dpi=200)
    plt.close()
    return chart_path


def _plot_ablation(ablation_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 5))
    short_names = ["完整 Hybrid\n(本方案)", "移除\n地理距離衰減", "移除\n預算契合度", "移除\n時段與情境"]
    x = np.arange(len(short_names))
    w = 0.25

    ax.bar(x - w, ablation_df["Precision@5"], width=w, label="Precision@5", color="#2980b9")
    ax.bar(x, ablation_df["Recall@10"], width=w, label="Recall@10", color="#27ae60")
    ax.bar(x + w, ablation_df["NDCG@10"], width=w, label="NDCG@10", color="#e67e22")

    ax.set_title("Hybrid Context-Aware 消融實驗 (Ablation Study)", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    ablation_chart_path = os.path.join(OUT_DIR, "ablation_comparison.png")
    plt.savefig(ablation_chart_path, dpi=200)
    plt.close()
    return ablation_chart_path


def evaluate():
    restaurants = pd.read_csv(os.path.join(DATA_DIR, "restaurants.csv"))
    users = pd.read_csv(os.path.join(DATA_DIR, "users.csv"))
    ratings = pd.read_csv(os.path.join(DATA_DIR, "ratings.csv"))

    # Time-based split: 前 80% 訓練，後 20% 測試
    ratings = ratings.sort_values("timestamp").reset_index(drop=True)
    split_idx = int(len(ratings) * 0.8)
    train_df = ratings.iloc[:split_idx].copy()
    test_df = ratings.iloc[split_idx:].copy()

    print(f"訓練集筆數: {len(train_df)}, 測試集筆數: {len(test_df)}")
    engine = RestaurantRecommenderEngine(restaurants, users, train_df)

    test_pos = test_df[test_df["rating"] >= 4].groupby("user_id")["restaurant_id"].apply(set).to_dict()
    eval_users = [u for u, items in test_pos.items() if len(items) > 0]
    total_restaurants = len(restaurants)

    methods = [
        ("popularity", "Popularity (熱門度基準)"),
        ("content", "Content-Based (內容過濾)"),
        ("item_knn", "Item-KNN (物品協同過濾)"),
        ("svd", "SVD (矩陣分解)"),
        ("hybrid", "Hybrid Context-Aware (本報告方案)"),
    ]

    results = [
        _evaluate_configuration(engine, test_df, test_pos, eval_users, total_restaurants, key, label)
        for key, label in methods
    ]

    summary_df = pd.DataFrame(results)
    summary_path = os.path.join(OUT_DIR, "metrics_summary.csv")
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print("\n=== 五種模型實驗評估結果 ===")
    print(summary_df.to_string(index=False))

    # 消融實驗 (Ablation Study)
    ablation_configs = [
        ("Hybrid (完整方案)", dict(use_distance=True, use_budget=True, use_context=True)),
        ("w/o 地理距離衰減", dict(use_distance=False, use_budget=True, use_context=True)),
        ("w/o 預算契合度", dict(use_distance=True, use_budget=False, use_context=True)),
        ("w/o 時段與情境", dict(use_distance=True, use_budget=True, use_context=False)),
    ]
    ablation_results = [
        _evaluate_configuration(engine, test_df, test_pos, eval_users, total_restaurants, "hybrid", label, **cfg)
        for label, cfg in ablation_configs
    ]
    ablation_df = pd.DataFrame(ablation_results)
    ablation_path = os.path.join(OUT_DIR, "ablation_summary.csv")
    ablation_df.to_csv(ablation_path, index=False, encoding="utf-8-sig")
    print("\n=== Hybrid 消融實驗結果 (Ablation Study) ===")
    print(ablation_df.to_string(index=False))

    chart_path = _plot_main_comparison(summary_df)
    ablation_chart_path = _plot_ablation(ablation_df)
    print(f"\n模型比較圖表已儲存至: {chart_path}")
    print(f"消融實驗圖表已儲存至: {ablation_chart_path}")
    print(f"成績單已儲存至: {summary_path} / {ablation_path}")


if __name__ == "__main__":
    evaluate()
