"""
app.py - Dashboard Streamlit: Phân tích bán hàng & hành vi khách hàng (tông hồng - trắng).
Chạy:  streamlit run app.py
"""
from __future__ import annotations

import html
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

import analytics as A
import chatbot as C

st.set_page_config(page_title="Superstore Insights", page_icon="🌸", layout="wide")

# ---------------------------------------------------------------- giao diện
PINK, DEEP, SOFT, PALE, INK = "#E0457B", "#B0245A", "#FFD3E3", "#FFF0F5", "#3D2530"
PALETTE = [PINK, "#F58AAE", DEEP, "#FFB6CE", "#7A1740", "#FF6B9D", "#FAD1E0"]
PINK_SCALE = [[0, "#FFF5F9"], [0.5, "#F58AAE"], [1, DEEP]]

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700&display=swap');
.stApp, h1, h2, h3, h4, p, label, li, td, th, input, textarea {{ font-family: 'Be Vietnam Pro', sans-serif; }}
.hero {{ background: linear-gradient(115deg, {SOFT} 0%, #FFFFFF 75%); border: 1px solid {SOFT};
        border-radius: 18px; padding: 22px 28px; margin: 0 0 14px 0; }}
.hero h1 {{ color: {DEEP}; margin: 0; font-size: 1.9rem; font-weight: 700; padding: 0; }}
.hero p {{ color: #7a4a5c; margin: 6px 0 0 0; }}
[data-testid="stMetric"] {{ background: {PALE}; border: 1px solid {SOFT}; border-left: 5px solid {PINK};
        padding: 12px 16px; border-radius: 12px; }}
[data-testid="stMetricValue"] {{ color: {DEEP}; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 6px; }}
.stTabs [data-baseweb="tab"] {{ background: {PALE}; border-radius: 10px 10px 0 0; padding: 8px 18px; }}
.stTabs [aria-selected="true"] {{ background: {PINK}; }}
.stTabs [aria-selected="true"] p {{ color: #FFFFFF; font-weight: 600; }}
.stTabs [data-baseweb="tab-highlight"] {{ background: {PINK}; }}
section[data-testid="stSidebar"] {{ background: {PALE}; border-right: 1px solid {SOFT}; }}
.rec-card {{ border: 1px solid {SOFT}; border-top: 4px solid {PINK}; border-radius: 12px;
        padding: 12px 14px; background: #fff; min-height: 150px; margin-bottom: 10px; }}
.rec-card b {{ color: {DEEP}; }}
.rec-card small {{ color: #8a6676; }}
</style>
""", unsafe_allow_html=True)


def style(fig, height=340):
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=10, r=10, t=50, b=10),
        font=dict(family="Be Vietnam Pro, sans-serif", color=INK), title_font_size=16,
        legend=dict(orientation="h", y=-0.18), paper_bgcolor="white", plot_bgcolor="white")
    return fig


usd = lambda x: f"${x:,.0f}"

# ---------------------------------------------------------------- nạp dữ liệu
DEFAULT_CSV = Path(__file__).parent / "Sample_-_Superstore.csv"


@st.cache_resource(show_spinner="Đang phân tích dữ liệu...")
def get_store(raw: bytes, churn_days: int) -> A.Store:
    return A.Store(A.load_data(raw), churn_days)


def _secret_key():
    try:
        return st.secrets.get("ANTHROPIC_API_KEY")
    except Exception:
        return None


with st.sidebar:
    st.markdown("### 🌸 Superstore Insights")
    up = st.file_uploader("Dữ liệu bán hàng (CSV)", type="csv",
                          help="Bỏ trống để dùng file Sample - Superstore.csv đi kèm.")
    churn_days = st.slider("Quá bao nhiêu ngày không mua = rời bỏ", 60, 365, 180, 30)
    st.markdown("---")
    st.markdown("**Chatbot AI**")
    key_in = st.text_input("Anthropic API key", type="password",
                           help="Bỏ trống để dùng chế độ offline (không cần key).")
    model = st.text_input("Model", value=os.environ.get("CLAUDE_MODEL", C.DEFAULT_MODEL))
api_key = key_in or _secret_key() or os.environ.get("ANTHROPIC_API_KEY")

if up is not None:
    raw = up.getvalue()
elif DEFAULT_CSV.exists():
    raw = DEFAULT_CSV.read_bytes()
else:
    st.info("Hãy tải file CSV bán hàng ở thanh bên để bắt đầu.")
    st.stop()

try:
    store = get_store(raw, churn_days)
except Exception as e:
    st.error(f"Không đọc được dữ liệu: {e}")
    st.stop()
df = store.df

st.markdown(f"""<div class="hero"><h1>🌸 Superstore Insights</h1>
<p>Phân tích bán hàng và hành vi khách hàng · {len(df):,} dòng · {df['customer_id'].nunique()} khách ·
{store.date_min:%d/%m/%Y} – {store.date_max:%d/%m/%Y}</p></div>""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["Tổng quan", "Khách hàng rời bỏ", "Mua cùng & gợi ý", "Trợ lý AI"])

# ================================================================ TAB 1
with tab1:
    METRICS = {"Doanh thu": "sales", "Lợi nhuận": "profit", "Số đơn": "orders",
               "Giá trị đơn TB": "aov"}
    c1, c2, c3, c4 = st.columns(4)
    all_years = sorted(df["year"].unique())
    years = c1.multiselect("Năm", all_years, default=all_years)
    regions = c2.multiselect("Khu vực", sorted(df["region"].unique()),
                             default=sorted(df["region"].unique()))
    cats = c3.multiselect("Danh mục", sorted(df["category"].unique()),
                          default=sorted(df["category"].unique()))
    m_label = c4.selectbox("Chỉ số hiển thị", list(METRICS))
    m = METRICS[m_label]

    d = df[df["year"].isin(years) & df["region"].isin(regions) & df["category"].isin(cats)]
    if d.empty:
        st.warning("Không có dữ liệu với bộ lọc hiện tại.")
    else:
        s = A.summarize(d)
        k = st.columns(5)
        k[0].metric("Tổng doanh thu", usd(s["sales"]))
        k[1].metric("Lợi nhuận", usd(s["profit"]), f"{s['margin']:.1%} biên")
        k[2].metric("Số đơn hàng", f"{s['orders']:,}")
        k[3].metric("Giá trị đơn TB", f"${s['aov']:,.2f}")
        k[4].metric("Số khách", f"{s['customers']:,}")

        a, b = st.columns(2)
        y = A.by_year(d).assign(year=lambda t: t["year"].astype(str))
        a.plotly_chart(style(px.bar(y, x="year", y=m, text_auto=".3s",
                                    title=f"{m_label} theo năm",
                                    color_discrete_sequence=[PINK])), key="ch_year")
        q = A.by_quarter(d).assign(year=lambda t: t["year"].astype(str))
        b.plotly_chart(style(px.bar(q, x="period", y=m, color="year",
                                    title=f"{m_label} theo quý",
                                    color_discrete_sequence=PALETTE)), key="ch_quarter")

        a, b = st.columns([1, 2])
        cat = A.by_category(d, "category")
        a.plotly_chart(style(px.pie(cat, names="category", values=m, hole=0.55,
                                    title=f"{m_label} theo danh mục",
                                    color_discrete_sequence=PALETTE), 380), key="ch_cat")
        sub = A.by_category(d, "sub_category").sort_values(m)
        b.plotly_chart(style(px.bar(sub, x=m, y="sub_category", orientation="h",
                                    title=f"{m_label} theo danh mục con",
                                    color_discrete_sequence=[PINK]), 380), key="ch_sub")

        st.markdown("#### Top 10 sản phẩm")
        by_label = st.radio("Xếp theo", ["Số lượng bán", "Doanh thu", "Lợi nhuận"],
                            horizontal=True)
        by = {"Số lượng bán": "quantity", "Doanh thu": "sales", "Lợi nhuận": "profit"}[by_label]
        tp = A.top_products(d, 10, by)
        tp["label"] = tp["product"].str.slice(0, 45)
        fig = px.bar(tp.iloc[::-1], x=by, y="label", orientation="h", text_auto=".3s",
                     hover_data={"product": True, "price": ":$.2f", "label": False},
                     color_discrete_sequence=[PINK], title=f"Top 10 theo {by_label.lower()}")
        st.plotly_chart(style(fig, 420), key="ch_top")
        st.dataframe(
            tp[["product", "category", "price", "quantity", "sales", "profit"]],
            hide_index=True,
            column_config={"product": "Sản phẩm", "category": "Danh mục",
                           "price": st.column_config.NumberColumn("Giá niêm yết", format="$%.2f"),
                           "quantity": "Đã bán",
                           "sales": st.column_config.NumberColumn("Doanh thu", format="$%.0f"),
                           "profit": st.column_config.NumberColumn("Lợi nhuận", format="$%.0f")})

# ================================================================ TAB 2
with tab2:
    c, info = store.customers, store.model_info
    lost = c["status"] == "Đã rời bỏ"
    high = (c["risk"] == "Cao") & ~lost
    k = st.columns(5)
    k[0].metric("Tỉ lệ rời bỏ", f"{lost.mean():.1%}")
    k[1].metric("Khách đã rời bỏ", f"{lost.sum():,}")
    k[2].metric("Đang hoạt động, nguy cơ cao", f"{high.sum():,}")
    k[3].metric("Doanh thu từ khách đã rời", f"{c.loc[lost, 'monetary'].sum() / c['monetary'].sum():.1%}")
    k[4].metric("AUC mô hình", f"{info['auc']:.2f}" if info["auc"] else "n/a")
    st.caption(f"Rời bỏ = không mua trong hơn {churn_days} ngày tính đến {store.date_max:%d/%m/%Y}. "
               "Xác suất rời bỏ = khả năng khách không mua lại trong 180 ngày tới.")

    with st.expander("Mô hình hoạt động thế nào? (đọc trước khi trình bày)"):
        st.markdown(f"""
- **RFM**: Recency (ngày từ lần mua cuối), Frequency (số đơn), Monetary (tổng chi) cho từng khách.
- **KMeans (k=4)** trên RFM (đã log) → VIP, Trung thành, Mới/Tiềm năng, Ngủ đông.
- **RandomForest** dự đoán xác suất không mua lại trong 180 ngày tới, huấn luyện trên {info['n_train']:,} mẫu
  (ảnh chụp mỗi 90 ngày, kiểm định trên mốc gần nhất theo thời gian). Có thêm đặc trưng *chu kỳ mua riêng*
  (`avg_gap`, `gap_ratio`: đã quá chu kỳ thường lệ bao nhiêu lần).
- **Lưu ý trung thực**: AUC ≈ {info['auc'] or 0:.2f} nghĩa là mô hình chỉ nhỉnh hơn đoán ngẫu nhiên một chút.
  Superstore là dữ liệu mẫu (tổng hợp) nên hành vi mua lại gần như ngẫu nhiên. Hãy dùng xác suất để
  **xếp thứ tự ưu tiên chăm sóc**; với dữ liệu thật, độ chính xác thường cao hơn nhiều.
""")

    a, b = st.columns(2)
    st_cnt = c["status"].value_counts().reset_index()
    a.plotly_chart(style(px.pie(st_cnt, names="status", values="count", hole=0.55,
                                title="Tỉ lệ khách hoạt động / rời bỏ",
                                color_discrete_sequence=[PINK, "#FFB6CE"])), key="ch_status")
    seg_order = ["VIP", "Trung thành", "Mới / Tiềm năng", "Ngủ đông"]
    seg_cnt = c["rfm_segment"].value_counts().reindex(seg_order).reset_index()
    b.plotly_chart(style(px.bar(seg_cnt, x="rfm_segment", y="count", text="count",
                                title="Số khách theo nhóm RFM (KMeans)",
                                color="rfm_segment", color_discrete_sequence=PALETTE)),
                   key="ch_seg")

    a, b = st.columns(2)
    a.plotly_chart(style(px.scatter(c, x="recency", y="monetary", color="rfm_segment",
                                    log_y=True, hover_name="customer_name",
                                    title="Lần mua gần nhất và tổng chi tiêu",
                                    labels={"recency": "Số ngày chưa mua", "monetary": "Tổng chi ($)"},
                                    color_discrete_sequence=PALETTE), 380), key="ch_scatter")
    b.plotly_chart(style(px.histogram(c, x="churn_prob", color="status", nbins=30,
                                      title="Phân bố xác suất rời bỏ",
                                      labels={"churn_prob": "Xác suất rời bỏ"},
                                      color_discrete_sequence=[PINK, "#FFB6CE"]), 380), key="ch_hist")

    st.markdown("#### Đặc điểm từng nhóm và hành động đề xuất")
    prof = (c.groupby("rfm_segment")
            .agg(customers=("customer_id", "count"), recency=("recency", "mean"),
                 frequency=("frequency", "mean"), monetary=("monetary", "mean"),
                 churn_prob=("churn_prob", "mean")).reindex(seg_order).reset_index())
    prof["action"] = prof["rfm_segment"].map(A.ACTIONS)
    st.dataframe(prof, hide_index=True, column_config={
        "rfm_segment": "Nhóm", "customers": "Số khách",
        "recency": st.column_config.NumberColumn("Ngày chưa mua (TB)", format="%.0f"),
        "frequency": st.column_config.NumberColumn("Số đơn (TB)", format="%.1f"),
        "monetary": st.column_config.NumberColumn("Chi tiêu (TB)", format="$%.0f"),
        "churn_prob": st.column_config.NumberColumn("Xác suất rời bỏ (TB)", format="%.2f"),
        "action": "Hành động đề xuất"})

    st.markdown("#### Danh sách khách nguy cơ cao: tặng voucher kéo lại")
    f1, f2 = st.columns([1, 2])
    only_active = f1.checkbox("Chỉ khách đang hoạt động", value=True)
    top_n = f2.slider("Số khách hiển thị", 10, 100, 20, 10)
    risk = c[~lost] if only_active else c
    risk = risk.sort_values(["churn_prob", "monetary"], ascending=False).head(top_n).copy()
    risk["churn_pct"] = risk["churn_prob"] * 100
    risk["action"] = risk["rfm_segment"].map(A.ACTIONS)
    show = ["customer_id", "customer_name", "rfm_segment", "recency", "gap_ratio",
            "frequency", "monetary", "churn_pct", "risk", "action"]
    st.dataframe(risk[show], hide_index=True, column_config={
        "customer_id": "Mã KH", "customer_name": "Tên", "rfm_segment": "Nhóm",
        "recency": "Ngày chưa mua",
        "gap_ratio": st.column_config.NumberColumn("Quá chu kỳ (lần)", format="%.1f"),
        "frequency": "Số đơn",
        "monetary": st.column_config.NumberColumn("Tổng chi", format="$%.0f"),
        "churn_pct": st.column_config.ProgressColumn("Xác suất rời bỏ", min_value=0,
                                                     max_value=100, format="%.0f%%"),
        "risk": "Mức nguy cơ", "action": "Hành động"})
    st.download_button("Tải danh sách (CSV)", risk[show].to_csv(index=False).encode("utf-8-sig"),
                       "khach_nguy_co.csv", "text/csv")

    imp = info["importance"]
    if not imp.empty:
        st.plotly_chart(style(px.bar(imp.iloc[::-1], x="importance", y="feature", orientation="h",
                                     title="Yếu tố ảnh hưởng nhất tới việc rời bỏ",
                                     color_discrete_sequence=[PINK]), 360), key="ch_imp")

# ================================================================ TAB 3
with tab3:
    st.markdown("#### Nhóm hàng nào hay được mua cùng nhau?")
    rs = store.rules_sub
    piv = rs.pivot(index="antecedent", columns="consequent", values="lift")
    st.plotly_chart(style(px.imshow(piv, color_continuous_scale=PINK_SCALE, aspect="auto",
                                    labels=dict(color="Lift", x="Cũng mua", y="Đã mua"),
                                    title="Lift giữa các danh mục con (lift > 1: mua cùng nhiều hơn ngẫu nhiên)"),
                          520), key="ch_heat")

    c1, c2 = st.columns(2)
    min_cnt = c1.slider("Tối thiểu số đơn mua cùng", 1, 30, 5)
    pairs = rs[(rs["antecedent"] < rs["consequent"]) & (rs["orders_together"] >= min_cnt)]
    st.dataframe(pairs.head(15)[["antecedent", "consequent", "orders_together", "support",
                                 "confidence", "lift"]], hide_index=True, column_config={
        "antecedent": "Nhóm A", "consequent": "Nhóm B", "orders_together": "Số đơn cùng",
        "support": st.column_config.NumberColumn("Support", format="%.3f"),
        "confidence": st.column_config.NumberColumn("Confidence (A→B)", format="%.3f"),
        "lift": st.column_config.NumberColumn("Lift", format="%.2f")})
    st.caption("Support: tỉ lệ đơn có cả A và B · Confidence: trong các đơn có A, bao nhiêu % có B · "
               "Lift > 1: A và B liên quan thật sự.")

    st.markdown("#### Gợi ý sản phẩm")
    prods = store.products.sort_values("quantity", ascending=False)
    sel = st.selectbox("Khách đang xem sản phẩm", prods["product"].tolist())
    n_rec = st.slider("Số gợi ý", 3, 8, 4)
    row = prods[prods["product"] == sel].iloc[0]
    st.markdown(f"**{sel}** · {row['category']} · giá ${row['price']:,.2f} · đã bán {row['quantity']:,} cái")
    rec = store.recommend(sel, n_rec)
    if rec.empty:
        st.info("Chưa đủ dữ liệu mua cùng cho sản phẩm này.")
    for i in range(0, len(rec), 4):
        cols = st.columns(4)
        for col, (_, r) in zip(cols, rec.iloc[i:i + 4].iterrows()):
            col.markdown(
                f"""<div class="rec-card"><b>{html.escape(r['product'][:70])}</b><br>
                <span>${r['price']:,.2f}</span><br>
                <small>{html.escape(r['source'])}<br>{int(r['orders_together'])} đơn cùng · lift {r['lift']:.1f}</small>
                </div>""", unsafe_allow_html=True)

# ================================================================ TAB 4
with tab4:
    mode = "Claude (function calling)" if api_key else "Offline (nhận diện từ khóa)"
    st.markdown("#### Hỏi đáp về dữ liệu cửa hàng")
    st.caption(f"Chế độ: {mode}. Bot chỉ trả lời bằng số liệu tra từ dữ liệu của hệ thống.")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    suggestions = ["Sản phẩm bán chạy nhất là gì, giá bao nhiêu?", "Doanh thu theo quý năm 2017",
                   "Có bao nhiêu khách đã rời bỏ?", "Khách nào sắp rời bỏ?",
                   "Danh mục nào lãi nhiều nhất?"]
    sc = st.columns(len(suggestions))
    for col, q in zip(sc, suggestions):
        col.button(q, key=f"sg_{q}", on_click=lambda q=q: st.session_state.update(pending=q))

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("trace"):
                with st.expander("Dữ liệu bot đã tra cứu"):
                    for t in msg["trace"]:
                        st.code(f"{t['tool']}({t['args']})", language="python")

    prompt = st.chat_input("Ví dụ: sản phẩm nào được mua nhiều nhất và giá bao nhiêu?")
    if not prompt and st.session_state.get("pending"):
        prompt = st.session_state.pop("pending")
    if prompt:
        history = list(st.session_state.messages)
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Đang tra cứu dữ liệu..."):
                text, trace, _ = C.answer(store, prompt, history, api_key, model)
            st.markdown(text)
            if trace:
                with st.expander("Dữ liệu bot đã tra cứu"):
                    for t in trace:
                        st.code(f"{t['tool']}({t['args']})", language="python")
        st.session_state.messages.append({"role": "assistant", "content": text, "trace": trace})
