"""
Top-N ranking evaluation for a trained ALS recommender.

This module computes Precision@k, Recall@k, MAP@k and NDCG@k for a trained
``pyspark.ml.recommendation.ALSModel`` using the standard offline top-N
recommendation protocol. The methodology is spelled out below because these
numbers are meant to be defensible under scrutiny.

METHODOLOGY
-----------
Inputs:
    - A trained ``ALSModel`` (userCol="user_id_int", itemCol="business_id_int").
    - ``train_df`` and ``test_df``, each with columns
      [user_id_int, business_id_int, rating].
    - ``k_values`` (default [10, 20]) and a ``user_sample`` cap.

Ground-truth relevant items (per user):
    The held-out (test) items the user rated with rating >= ``relevance_threshold``
    (default 4.0 stars). High-star held-out items are treated as the items the
    user "would have liked", i.e. the positives a good recommender should surface.

Qualifying users:
    We evaluate only users who (a) have >= 1 relevant held-out test item AND
    (b) appeared in the TRAIN set (so ALS actually learned a latent factor for
    them; cold users have no factors and cannot be scored). ``n_qualifying_users``
    is the count of such users.

User sampling (for scale):
    If the qualifying-user count exceeds ``user_sample``, we draw a UNIFORM RANDOM
    sample of exactly ``user_sample`` users using ``orderBy(rand(seed)).limit(...)``
    with seed=42 (an exact-count seeded sample; ``DataFrame.sample(fraction)`` would
    not give an exact count). ``n_eval_users`` records the count actually evaluated.

Candidate generation + seen-item exclusion (standard top-N protocol):
    1. ``model.recommendForUserSubset(usersDF, N)`` with N = max(k) + buffer
       (default buffer 200) so that after removing seen items we still have
       enough candidates to fill the largest k.
    2. Explode the recommendation array into (user, item, als_score) rows.
    3. ANTI-JOIN against the user's TRAIN interactions to EXCLUDE items the user
       already interacted with in training. This is the conventional protocol:
       we score the model on its ability to recommend NEW items, not to re-surface
       items the user already consumed.
    4. RE-RANK the survivors per user by descending ALS score using a window
       ``row_number()`` (the anti-join can leave gaps in the original order), then
       keep the top-k for each k.

Per-user metrics (binary relevance), then averaged over evaluated users:
    Let R = relevant set (size |R|), and let the ranked top-k recommendation list
    be p_1..p_k.
    - precision@k = |{p_1..p_k} ∩ R| / k
    - recall@k    = |{p_1..p_k} ∩ R| / |R|
    - AP@k (truncated average precision):
          AP@k = (1 / min(|R|, k)) * sum_{i=1..k} [ p_i ∈ R ] * Precision@i
      where Precision@i = (# relevant in p_1..p_i) / i. The normalizer
      min(|R|, k) makes AP@k = 1.0 achievable when all relevant items that can
      fit in k are ranked first.
    - NDCG@k (binary gains):
          DCG@k  = sum_{i=1..k} [ p_i ∈ R ] / log2(i + 1)
          IDCG@k = sum_{i=1..min(|R|, k)} 1 / log2(i + 1)
          NDCG@k = DCG@k / IDCG@k
    Aggregate Precision@k / Recall@k / MAP@k / NDCG@k = mean over evaluated users.

Two computation paths, cross-checked:
    PRIMARY: ``pyspark.mllib.evaluation.RankingMetrics``. In pyspark 3.5.0 it
    natively exposes ``precisionAt(k)``, ``recallAt(k)``, ``meanAveragePrecisionAt(k)``
    and ``ndcgAt(k)`` (method presence confirmed on the installed build) with the
    standard binary-relevance semantics above. Note RankingMetrics computes NDCG
    with a natural-log discount while the manual cross-check uses log2; the base
    cancels in the DCG/IDCG ratio, so the two NDCG values still agree. We build an
    RDD of
    (predicted_item_list_top_maxk, ground_truth_relevant_list) and read each metric
    off RankingMetrics.
    CROSS-CHECK: the same four metrics are also computed manually with the explicit
    formulas above (DataFrame/Python) and returned under ``*_manual`` keys so the
    two paths can be compared. They should agree to floating-point tolerance.
"""
import math

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F


def _relevant_items_per_user(test_df: DataFrame, relevance_threshold: float) -> DataFrame:
    """Per-user list of relevant (held-out, rating >= threshold) test items."""
    rel = test_df.filter(F.col("rating") >= F.lit(relevance_threshold))
    return rel.groupBy("user_id_int").agg(
        F.collect_set("business_id_int").alias("relevant_items")
    )


def _metrics_from_eval_df(eval_df, k_values, max_k):
    """Compute Precision/Recall/MAP/NDCG@k from a DataFrame with columns
    [pred_items (ordered array<int> top-max_k), relevant_items (array<int>)].
    Uses RankingMetrics (primary) + an explicit manual cross-check. Shared by the
    ALS evaluator and the popularity baseline so both use identical math."""
    from pyspark.mllib.evaluation import RankingMetrics

    pred_and_labels = eval_df.select("pred_items", "relevant_items").rdd.map(
        lambda r: (list(r["pred_items"]), list(r["relevant_items"]))
    ).cache()
    rm = RankingMetrics(pred_and_labels)
    results = {}
    for k in k_values:
        results[str(k)] = {
            "precision_at_k": float(rm.precisionAt(k)),
            "recall_at_k": float(rm.recallAt(k)),
            "map_at_k": float(rm.meanAveragePrecisionAt(k)),
            "ndcg_at_k": float(rm.ndcgAt(k)),
        }

    def _per_user(pred_items, relevant_items, k):
        rel = set(relevant_items)
        n_rel = len(rel)
        if n_rel == 0:
            return (0.0, 0.0, 0.0, 0.0)
        topk = list(pred_items)[:k]
        hits = 0
        dcg = 0.0
        ap_sum = 0.0
        for i, item in enumerate(topk, start=1):
            if item in rel:
                hits += 1
                dcg += 1.0 / math.log2(i + 1)
                ap_sum += hits / i
        denom = min(n_rel, k)
        idcg = sum(1.0 / math.log2(i + 1) for i in range(1, denom + 1))
        return (hits / k, hits / n_rel, (ap_sum / denom) if denom else 0.0, (dcg / idcg) if idcg else 0.0)

    rows = eval_df.select("pred_items", "relevant_items").collect()
    n = len(rows) if rows else 1
    for k in k_values:
        p = r = ap = nd = 0.0
        for row in rows:
            a, b, c, d = _per_user(row["pred_items"], row["relevant_items"], k)
            p += a
            r += b
            ap += c
            nd += d
        results[str(k)].update({
            "precision_at_k_manual": p / n,
            "recall_at_k_manual": r / n,
            "map_at_k_manual": ap / n,
            "ndcg_at_k_manual": nd / n,
        })
    pred_and_labels.unpersist()
    return results


def evaluate_popularity_baseline(
    train_df: DataFrame,
    test_df: DataFrame,
    k_values=None,
    user_sample: int = 50000,
    rec_buffer: int = 200,
    relevance_threshold: float = 4.0,
    seed: int = 42,
) -> dict:
    """Most-popular-items ranking baseline, evaluated on the SAME protocol and the
    SAME seeded user sample as ``evaluate_ranking`` (same seed -> same users), so
    "ALS vs most-popular" is a fair head-to-head.

    Candidate generation: the globally most-frequent items in TRAIN (by interaction
    count) are recommended to every user, then the user's seen (train) items are
    excluded and the list is truncated to k. This is the standard non-personalized
    baseline a recommender must beat.
    """
    if k_values is None:
        k_values = [10, 20]
    k_values = sorted(int(k) for k in k_values)
    max_k = max(k_values)
    rec_n = max_k + rec_buffer

    relevant_df = _relevant_items_per_user(test_df, relevance_threshold).cache()
    train_users = train_df.select("user_id_int").distinct()
    qualifying = relevant_df.select("user_id_int").join(train_users, "user_id_int", "inner").cache()
    n_qualifying = qualifying.count()
    if n_qualifying == 0:
        relevant_df.unpersist()
        qualifying.unpersist()
        return {str(k): {} for k in k_values}

    if n_qualifying > user_sample:
        users_df = qualifying.orderBy(F.rand(seed)).limit(int(user_sample))
    else:
        users_df = qualifying
    users_df = users_df.cache()
    n_eval_users = users_df.count()

    # Global most-popular items in train, with a popularity rank (1 = most popular).
    pop = (
        train_df.groupBy("business_id_int").count()
        .orderBy(F.col("count").desc(), F.col("business_id_int").asc())
        .limit(rec_n)
    )
    w_pop = Window.orderBy(F.col("count").desc(), F.col("business_id_int").asc())
    pop = pop.withColumn("pop_rank", F.row_number().over(w_pop)).select("business_id_int", "pop_rank")

    # Recommend the same popular list to every evaluated user (cross join), exclude seen.
    cand = users_df.crossJoin(F.broadcast(pop))
    train_pairs = train_df.select("user_id_int", "business_id_int").distinct()
    unseen = cand.join(train_pairs, ["user_id_int", "business_id_int"], "left_anti")
    w = Window.partitionBy("user_id_int").orderBy(F.col("pop_rank").asc())
    ranked = unseen.withColumn("rank", F.row_number().over(w)).filter(F.col("rank") <= F.lit(max_k))
    pred_lists = (
        ranked.groupBy("user_id_int")
        .agg(F.collect_list(F.struct("rank", "business_id_int")).alias("ri"))
        .select(
            "user_id_int",
            F.transform(F.array_sort("ri"), lambda s: s.getField("business_id_int")).alias("pred_items"),
        )
    )
    eval_df = (
        users_df.join(pred_lists, "user_id_int", "left")
        .join(relevant_df, "user_id_int", "inner")
        .withColumn("pred_items", F.coalesce(F.col("pred_items"), F.array().cast("array<int>")))
    ).cache()

    results = _metrics_from_eval_df(eval_df, k_values, max_k)
    results["n_eval_users"] = int(n_eval_users)
    results["n_qualifying_users"] = int(n_qualifying)
    results["method"] = "most_popular_items (non-personalized)"
    for df in (relevant_df, qualifying, users_df, eval_df):
        df.unpersist()
    return results


def evaluate_ranking(
    model,
    train_df: DataFrame,
    test_df: DataFrame,
    k_values=None,
    user_sample: int = 50000,
    rec_buffer: int = 200,
    relevance_threshold: float = 4.0,
    seed: int = 42,
) -> dict:
    """
    Compute top-N ranking metrics (Precision/Recall/MAP/NDCG @ k) for a trained ALS model.

    See the module docstring for the full, defensible methodology.

    Args:
        model: trained pyspark.ml.recommendation.ALSModel
        train_df: training interactions [user_id_int, business_id_int, rating]
        test_df: test interactions [user_id_int, business_id_int, rating]
        k_values: list of cutoffs, e.g. [10, 20]
        user_sample: max number of qualifying users to evaluate (uniform seeded sample if exceeded)
        rec_buffer: extra candidates beyond max(k) to survive seen-item filtering
        relevance_threshold: minimum rating for a held-out item to count as relevant
        seed: random seed for user sampling

    Returns:
        dict keyed by str(k) with Precision@k, Recall@k, MAP@k, NDCG@k (RankingMetrics path)
        plus *_manual cross-check values, and top-level n_eval_users / n_qualifying_users /
        relevance_threshold / max_k / rec_n.
    """
    if k_values is None:
        k_values = [10, 20]
    k_values = sorted(int(k) for k in k_values)
    max_k = max(k_values)
    rec_n = max_k + rec_buffer

    # --- Ground truth: relevant held-out items per user ------------------------
    relevant_df = _relevant_items_per_user(test_df, relevance_threshold).cache()

    # --- Qualifying users: have >=1 relevant test item AND appear in train -----
    train_users = train_df.select("user_id_int").distinct()
    qualifying = relevant_df.select("user_id_int").join(train_users, "user_id_int", "inner").cache()
    n_qualifying_users = qualifying.count()

    if n_qualifying_users == 0:
        relevant_df.unpersist()
        qualifying.unpersist()
        out = {str(k): {} for k in k_values}
        out["n_eval_users"] = 0
        out["n_qualifying_users"] = 0
        out["relevance_threshold"] = float(relevance_threshold)
        out["max_k"] = max_k
        out["rec_n"] = rec_n
        return out

    # --- Uniform seeded sample of qualifying users (exact count) ---------------
    if n_qualifying_users > user_sample:
        users_df = qualifying.orderBy(F.rand(seed)).limit(int(user_sample))
    else:
        users_df = qualifying
    users_df = users_df.cache()
    n_eval_users = users_df.count()

    # --- Candidate generation via recommendForUserSubset -----------------------
    recs = model.recommendForUserSubset(users_df, rec_n)
    # recs: user_id_int, recommendations: array<struct<business_id_int:int, rating:float>>
    exploded = recs.select(
        "user_id_int",
        F.posexplode("recommendations").alias("pos", "rec"),
    ).select(
        "user_id_int",
        F.col("rec.business_id_int").alias("business_id_int"),
        F.col("rec.rating").alias("als_score"),
    )

    # --- Seen-item exclusion: anti-join against TRAIN interactions -------------
    train_pairs = train_df.select("user_id_int", "business_id_int").distinct()
    unseen = exploded.join(train_pairs, ["user_id_int", "business_id_int"], "left_anti")

    # --- Re-rank survivors per user by descending ALS score (anti-join leaves gaps) ---
    w = Window.partitionBy("user_id_int").orderBy(F.col("als_score").desc(), F.col("business_id_int").asc())
    ranked = unseen.withColumn("rank", F.row_number().over(w))

    # Keep up to max_k per user; collect the ordered prediction list once.
    # We collect (rank, business_id_int) structs, then array_sort them: the default
    # struct ordering is lexicographic by field order, so sorting by the leading
    # `rank` field reproduces the descending-score top-k order, after which we
    # project out just the item ids. collect_list itself is not order-guaranteed,
    # which is exactly why we carry `rank` and re-sort.
    topk_all = ranked.filter(F.col("rank") <= F.lit(max_k))
    pred_lists = (
        topk_all.groupBy("user_id_int")
        .agg(F.collect_list(F.struct("rank", "business_id_int")).alias("rank_items"))
        .select(
            "user_id_int",
            F.transform(F.array_sort("rank_items"), lambda s: s.getField("business_id_int")).alias("pred_items"),
        )
    )

    # Join predictions with ground truth. Users with zero unseen candidates get an
    # empty predicted list (left join + coalesce), so they still count toward the mean.
    eval_df = (
        users_df.join(pred_lists, "user_id_int", "left")
        .join(relevant_df, "user_id_int", "inner")
        .withColumn("pred_items", F.coalesce(F.col("pred_items"), F.array().cast("array<int>")))
    ).cache()

    # ===========================================================================
    # PRIMARY PATH: pyspark.mllib RankingMetrics
    # ===========================================================================
    from pyspark.mllib.evaluation import RankingMetrics

    # RDD of (predicted_top_maxk_list, ground_truth_relevant_list)
    pred_and_labels = eval_df.select("pred_items", "relevant_items").rdd.map(
        lambda r: (list(r["pred_items"]), list(r["relevant_items"]))
    )
    pred_and_labels = pred_and_labels.cache()
    rm = RankingMetrics(pred_and_labels)

    results = {}
    for k in k_values:
        results[str(k)] = {
            "precision_at_k": float(rm.precisionAt(k)),
            "recall_at_k": float(rm.recallAt(k)),
            "map_at_k": float(rm.meanAveragePrecisionAt(k)),
            "ndcg_at_k": float(rm.ndcgAt(k)),
        }

    # ===========================================================================
    # CROSS-CHECK PATH: explicit manual formulas (binary relevance)
    # ===========================================================================
    def _per_user_metrics(pred_items, relevant_items, k):
        rel = set(relevant_items)
        n_rel = len(rel)
        topk = list(pred_items)[:k]
        if n_rel == 0:
            return (0.0, 0.0, 0.0, 0.0)
        hits = 0
        dcg = 0.0
        ap_sum = 0.0
        for i, item in enumerate(topk, start=1):
            if item in rel:
                hits += 1
                dcg += 1.0 / math.log2(i + 1)
                ap_sum += hits / i  # precision@i at a relevant hit position
        precision = hits / k
        recall = hits / n_rel
        denom = min(n_rel, k)
        ap = ap_sum / denom if denom > 0 else 0.0
        idcg = sum(1.0 / math.log2(i + 1) for i in range(1, denom + 1))
        ndcg = dcg / idcg if idcg > 0 else 0.0
        return (precision, recall, ap, ndcg)

    rows = eval_df.select("pred_items", "relevant_items").collect()
    for k in k_values:
        p_sum = r_sum = ap_sum_all = ndcg_sum = 0.0
        for row in rows:
            p, r, ap, ndcg = _per_user_metrics(row["pred_items"], row["relevant_items"], k)
            p_sum += p
            r_sum += r
            ap_sum_all += ap
            ndcg_sum += ndcg
        n = len(rows) if rows else 1
        results[str(k)].update(
            {
                "precision_at_k_manual": p_sum / n,
                "recall_at_k_manual": r_sum / n,
                "map_at_k_manual": ap_sum_all / n,
                "ndcg_at_k_manual": ndcg_sum / n,
            }
        )

    results["n_eval_users"] = int(n_eval_users)
    results["n_qualifying_users"] = int(n_qualifying_users)
    results["relevance_threshold"] = float(relevance_threshold)
    results["max_k"] = int(max_k)
    results["rec_n"] = int(rec_n)

    # Cleanup cached frames
    for df in (relevant_df, qualifying, users_df, eval_df):
        df.unpersist()
    pred_and_labels.unpersist()

    return results
