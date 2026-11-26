"""
analytics.py - Toàn bộ logic phân tích dữ liệu (không phụ thuộc Streamlit).
Dùng chung cho dashboard (app.py) và chatbot (chatbot.py).
"""
from __future__ import annotations

import difflib
import io

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------------------------------
# 1. NẠP VÀ CHUẨN HÓA DỮ LIỆU
# --------------------------------------------------------------------------
COLS = {
    "Order ID": "order_id", "Order Date": "order_date", "Ship Date": "ship_date",
    "Ship Mode": "ship_mode", "Customer ID": "customer_id",
    "Customer Name": "customer_name", "Segment": "customer_type",
    "City": "city", "State": "state", "Region": "region",
    "Product ID": "product_id", "Category": "category",
    "Sub-Category": "sub_category", "Product Name": "product",
    "Sales": "sales", "Quantity": "quantity", "Discount": "discount",
    "Profit": "profit",
}


def _parse_dates(s: pd.Series) -> pd.Series:
    out = pd.to_datetime(s, format="%m/%d/%Y", errors="coerce")
    if out.isna().mean() > 0.5:  # định dạng khác -> để pandas tự đoán
        out = pd.to_datetime(s, errors="coerce")
    return out


def load_data(raw: bytes) -> pd.DataFrame:
    """Đọc CSV Superstore (file gốc dùng encoding latin-1) và thêm cột dẫn xuất."""
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    df = pd.read_csv(io.StringIO(text)).rename(columns=COLS)
    missing = set(COLS.values()) - set(df.columns)
    if missing:
        raise ValueError(f"File thiếu cột: {sorted(missing)}")
    df["order_date"] = _parse_dates(df["order_date"])
    df["ship_date"] = _parse_dates(df["ship_date"])
    df = df.dropna(subset=["order_date"]).copy()
    df["year"] = df["order_date"].dt.year
    df["quarter"] = df["order_date"].dt.quarter
    df["period"] = df["year"].astype(str) + "-Q" + df["quarter"].astype(str)
    # Sales trong Superstore là doanh thu SAU giảm giá -> suy ra đơn giá niêm yết
    denom = (df["quantity"] * (1 - df["discount"])).replace(0, np.nan)
    df["unit_price"] = df["sales"] / denom
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------
# 2. THỐNG KÊ BÁN HÀNG
# --------------------------------------------------------------------------
def summarize(d: pd.DataFrame) -> dict:
    sales, profit = float(d["sales"].sum()), float(d["profit"].sum())
    orders = int(d["order_id"].nunique())
    return {
        "sales": sales, "profit": profit, "orders": orders,
        "customers": int(d["customer_id"].nunique()),
        "aov": sales / orders if orders else 0.0,
        "margin": profit / sales if sales else 0.0,
    }


def group_summary(d: pd.DataFrame, by) -> pd.DataFrame:
    g = d.groupby(by).agg(
        sales=("sales", "sum"), profit=("profit", "sum"),
        orders=("order_id", "nunique"), quantity=("quantity", "sum"),
        customers=("customer_id", "nunique"),
    ).reset_index()
    g["aov"] = g["sales"] / g["orders"]
    return g


def by_year(d):
    return group_summary(d, "year").sort_values("year")


def by_quarter(d):
    return group_summary(d, ["year", "quarter", "period"]).sort_values(["year", "quarter"])


def by_category(d, level="category"):
    return group_summary(d, level).sort_values("sales", ascending=False)


def product_table(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby("product").agg(
        category=("category", "first"), sub_category=("sub_category", "first"),
        price=("unit_price", "median"), price_min=("unit_price", "min"),
        price_max=("unit_price", "max"), quantity=("quantity", "sum"),
        sales=("sales", "sum"), profit=("profit", "sum"),
        orders=("order_id", "nunique"),
    ).reset_index()
    return g


def top_products(d: pd.DataFrame, n=10, by="quantity") -> pd.DataFrame:
    return product_table(d).sort_values(by, ascending=False).head(n).reset_index(drop=True)


def find_product(names, query: str, cutoff=0.5) -> list[str]:
    """Tìm tên sản phẩm gần đúng: khớp chính xác -> chứa chuỗi -> gần giống."""
    q = query.strip().lower()
    if not q:
        return []
    low = {n.lower(): n for n in names}
    if q in low:
        return [low[q]]
    sub = sorted([o for l, o in low.items() if q in l], key=len)
    if sub:
        return sub[:5]
    return [low[m] for m in difflib.get_close_matches(q, list(low), n=5, cutoff=cutoff)]


# --------------------------------------------------------------------------
# 3. KHÁCH HÀNG: RFM + KMEANS + DỰ ĐOÁN RỜI BỎ
# --------------------------------------------------------------------------
FEATS = ["recency", "frequency", "monetary", "tenure", "avg_order", "avg_discount",
         "margin", "avg_gap", "gap_ratio", "orders_365"]


def _feature_table(d: pd.DataFrame, asof: pd.Timestamp) -> pd.DataFrame:
    """Đặc trưng của từng khách tại thời điểm `asof` (chỉ dùng dữ liệu <= asof)."""
    h = d[d["order_date"] <= asof]
    f = h.groupby("customer_id").agg(
        last=("order_date", "max"), first=("order_date", "min"),
        frequency=("order_id", "nunique"), monetary=("sales", "sum"),
        profit=("profit", "sum"), avg_discount=("discount", "mean"),
    )
    f["recency"] = (asof - f["last"]).dt.days
    f["tenure"] = (asof - f["first"]).dt.days
    f["avg_order"] = f["monetary"] / f["frequency"]
    f["margin"] = (f["profit"] / f["monetary"].replace(0, np.nan)).fillna(0).clip(-1, 1)
    # chu kỳ mua riêng của từng khách: khoảng cách trung bình giữa 2 đơn
    o = h.drop_duplicates(["customer_id", "order_id"]).sort_values(["customer_id", "order_date"])
    gap = o.groupby("customer_id")["order_date"].diff().dt.days
    avg_gap = gap.groupby(o["customer_id"]).mean()
    f["avg_gap"] = avg_gap.reindex(f.index).fillna(f["tenure"].clip(lower=1) + 60).clip(lower=7)
    f["gap_ratio"] = f["recency"] / f["avg_gap"]  # >1: đã quá chu kỳ mua thường lệ
    recent = o[o["order_date"] > asof - pd.Timedelta(days=365)]
    f["orders_365"] = recent.groupby("customer_id").size().reindex(f.index).fillna(0)
    return f[FEATS]


def _name_clusters(r: pd.DataFrame) -> dict:
    prof = r.groupby("cluster")[["recency", "frequency", "monetary"]].mean()
    names = {prof["recency"].idxmax(): "Ngủ đông"}
    rest = prof.drop(index=prof["recency"].idxmax()).sort_values("monetary", ascending=False)
    for idx, label in zip(rest.index, ["VIP", "Trung thành", "Mới / Tiềm năng"]):
        names[idx] = label
    return names


def build_customer_table(d: pd.DataFrame, churn_days=180, horizon=180, seed=42):
    """Trả về (bảng khách hàng, thông tin mô hình)."""
    last = d["order_date"].max()
    snapshot = last + pd.Timedelta(days=1)

    # --- RFM hiện tại ---
    g = d.groupby("customer_id")
    r = g.agg(customer_name=("customer_name", "first"),
              customer_type=("customer_type", "first"),
              state=("state", "first"),
              last_order=("order_date", "max"),
              frequency=("order_id", "nunique"),
              monetary=("sales", "sum"), profit=("profit", "sum"))
    r["recency"] = (snapshot - r["last_order"]).dt.days
    r["status"] = np.where(r["recency"] > churn_days, "Đã rời bỏ", "Đang hoạt động")

    # --- KMeans chia nhóm trên RFM (log để bớt lệch) ---
    X = StandardScaler().fit_transform(np.log1p(r[["recency", "frequency", "monetary"]]))
    r["cluster"] = KMeans(n_clusters=4, n_init=10, random_state=seed).fit_predict(X)
    r["rfm_segment"] = r["cluster"].map(_name_clusters(r))

    # --- Mô hình dự đoán: "có mua lại trong `horizon` ngày tới không?" ---
    # Lùi thời gian nhiều mốc (mỗi 90 ngày): đặc trưng tại mốc, nhãn = có quay lại
    # trong `horizon` ngày sau đó hay không. Kiểm định bằng mốc gần nhất (theo thời gian).
    first = d["order_date"].min()
    cuts = [last - pd.Timedelta(days=horizon + 90 * k) for k in range(8)]
    cuts = [c for c in cuts if c >= first + pd.Timedelta(days=180)]
    frames = []
    for c in cuts:
        X = _feature_table(d, c)
        back = set(d.loc[(d["order_date"] > c) &
                         (d["order_date"] <= c + pd.Timedelta(days=horizon)), "customer_id"])
        X["y"] = (~X.index.isin(back)).astype(int)
        X["cut"] = c
        frames.append(X)
    data = pd.concat(frames) if frames else pd.DataFrame()
    info = {"horizon": horizon, "churn_days": churn_days, "auc": None,
            "n_train": int(len(data)), "base_rate": float(data["y"].mean()) if len(data) else 0.0,
            "importance": pd.DataFrame(columns=["feature", "importance"])}

    X_now = _feature_table(d, snapshot).loc[r.index]
    r["avg_gap"], r["gap_ratio"] = X_now["avg_gap"], X_now["gap_ratio"]
    if len(data) < 200 or data["y"].nunique() < 2 or len(cuts) < 2:
        r["churn_prob"] = (r["recency"] / (r["recency"] + churn_days)).clip(0, 1)
    else:
        test = data[data["cut"] == max(cuts)]
        train = data[data["cut"] != max(cuts)]
        mk = lambda: RandomForestClassifier(
            n_estimators=300, max_depth=5, min_samples_leaf=10,
            random_state=seed, n_jobs=-1)
        if test["y"].nunique() == 2:
            m0 = mk().fit(train[FEATS], train["y"])
            info["auc"] = float(roc_auc_score(test["y"], m0.predict_proba(test[FEATS])[:, 1]))
        model = mk().fit(data[FEATS], data["y"])
        r["churn_prob"] = model.predict_proba(X_now[FEATS])[:, 1]
        info["importance"] = (pd.DataFrame({"feature": FEATS,
                                            "importance": model.feature_importances_})
                              .sort_values("importance", ascending=False))

    # Mức nguy cơ theo thứ hạng (20% cao nhất = Cao, 30% kế tiếp = Trung bình)
    pct = r["churn_prob"].rank(pct=True, method="first")
    r["risk"] = np.where(pct > 0.8, "Cao", np.where(pct > 0.5, "Trung bình", "Thấp"))
    return r.reset_index(), info


ACTIONS = {
    "VIP": "Quà tri ân / chăm sóc riêng, ưu đãi độc quyền",
    "Trung thành": "Tích điểm, ưu tiên sản phẩm mới, mời giới thiệu bạn bè",
    "Mới / Tiềm năng": "Voucher đơn kế tiếp, gợi ý sản phẩm mua cùng",
    "Ngủ đông": "Voucher kéo lại (giảm sâu, có hạn), email nhắc nhớ",
}


# --------------------------------------------------------------------------
# 4. SẢN PHẨM MUA CÙNG (MARKET BASKET) + GỢI Ý
# --------------------------------------------------------------------------
def pair_rules(d: pd.DataFrame, level="sub_category", min_count=2) -> pd.DataFrame:
    """Luật kết hợp dạng cặp A -> B: support, confidence, lift, cosine.
    (Tự cài bằng ma trận thưa, tương đương apriori với itemset độ dài 2.)"""
    t = d[["order_id", level]].drop_duplicates()
    oi, ii = t["order_id"].astype("category"), t[level].astype("category")
    X = sparse.csr_matrix((np.ones(len(t)), (oi.cat.codes, ii.cat.codes)),
                          shape=(len(oi.cat.categories), len(ii.cat.categories)))
    items = np.array(ii.cat.categories)
    n = X.shape[0]
    cnt = np.asarray(X.sum(axis=0)).ravel()
    co = (X.T @ X).tocoo()
    m = (co.row != co.col) & (co.data >= min_count)
    a, b, c = co.row[m], co.col[m], co.data[m]
    out = pd.DataFrame({
        "antecedent": items[a], "consequent": items[b],
        "orders_together": c.astype(int),
        "support": c / n,
        "confidence": c / cnt[a],
        "lift": (c / cnt[a]) / (cnt[b] / n),
        "cosine": c / np.sqrt(cnt[a] * cnt[b]),
    })
    return out.sort_values(["lift", "orders_together"], ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------
# 5. STORE: gom mọi thứ để dashboard và chatbot cùng dùng
# --------------------------------------------------------------------------
class Store:
    def __init__(self, df: pd.DataFrame, churn_days: int = 180):
        self.df = df
        self.churn_days = churn_days
        self.date_min, self.date_max = df["order_date"].min(), df["order_date"].max()
        self.products = product_table(df)
        self.customers, self.model_info = build_customer_table(df, churn_days)
        self.rules_sub = pair_rules(df, "sub_category", min_count=1)
        self.rules_prod = pair_rules(df, "product", min_count=2)

    # --- gợi ý sản phẩm ---
    def recommend(self, product: str, n: int = 5) -> pd.DataFrame:
        cols = ["product", "source", "orders_together", "confidence", "lift", "price"]
        price = self.products.set_index("product")["price"]
        r = (self.rules_prod[self.rules_prod["antecedent"] == product]
             .sort_values(["cosine", "orders_together"], ascending=False).head(n))
        out = pd.DataFrame({
            "product": r["consequent"], "source": "Hay được mua cùng đơn",
            "orders_together": r["orders_together"], "confidence": r["confidence"],
            "lift": r["lift"], "price": r["consequent"].map(price)})
        if len(out) < n:  # sản phẩm hiếm -> gợi ý theo nhóm hàng liên quan
            row = self.products[self.products["product"] == product]
            if not row.empty:
                sub = row.iloc[0]["sub_category"]
                rs = self.rules_sub[self.rules_sub["antecedent"] == sub].sort_values(
                    "lift", ascending=False)
                have = set(out["product"]) | {product}
                extra = []
                for _, rr in rs.iterrows():
                    cand = (self.products[self.products["sub_category"] == rr["consequent"]]
                            .sort_values("quantity", ascending=False))
                    for _, p in cand.head(2).iterrows():
                        if p["product"] not in have:
                            have.add(p["product"])
                            extra.append({"product": p["product"],
                                          "source": f"Nhóm '{rr['consequent']}' hay đi cùng '{sub}'",
                                          "orders_together": int(rr["orders_together"]),
                                          "confidence": rr["confidence"], "lift": rr["lift"],
                                          "price": p["price"]})
                    if len(out) + len(extra) >= n:
                        break
                if extra:
                    out = pd.concat([out, pd.DataFrame(extra)], ignore_index=True)
        return out.head(n)[cols].reset_index(drop=True)
