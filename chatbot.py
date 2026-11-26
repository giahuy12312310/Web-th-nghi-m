"""
chatbot.py - Chatbot AI trả lời CHỈ dựa trên dữ liệu của hệ thống.

Cách hoạt động (function calling / tool use):
  1. Gửi câu hỏi + danh sách "công cụ" (hàm pandas) cho Claude.
  2. Claude chọn công cụ và tham số  ->  code của mình chạy và lấy số liệu thật.
  3. Gửi kết quả lại cho Claude để diễn đạt thành câu trả lời tự nhiên.
Không có API key thì tự động chuyển sang chế độ offline (nhận diện từ khóa).
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

import analytics as A

DEFAULT_MODEL = "claude-sonnet-5-5"

SYSTEM = """Bạn là trợ lý phân tích dữ liệu của một cửa hàng bán lẻ (bộ dữ liệu Superstore, tiền tệ USD).
Quy tắc:
- Mọi con số PHẢI lấy từ kết quả của công cụ. Không tự đoán hay bịa số liệu.
- Cần nhiều bước thì gọi nhiều công cụ (ví dụ: top_products rồi product_info để lấy giá).
- Nếu công cụ không có dữ liệu cho câu hỏi, nói rõ là hệ thống chưa có thông tin đó.
- Trả lời ngắn gọn, thân thiện, bằng ngôn ngữ người dùng đang dùng (mặc định tiếng Việt).
  Số tiền ghi dạng $1,234.56; nêu rõ đơn vị (cái, đơn, khách...).
- 'Giá' của sản phẩm là đơn giá niêm yết ước tính (trước giảm giá)."""

# ----------------------------------------------------------------------------
# CÁC CÔNG CỤ (hàm pandas)
# ----------------------------------------------------------------------------
def _py(x):
    """Chuyển numpy/pandas sang kiểu Python thuần để dump JSON."""
    if isinstance(x, pd.DataFrame):
        return _py(x.to_dict("records"))
    if isinstance(x, dict):
        return {str(k): _py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_py(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if pd.isna(x) else round(float(x), 2)
    if isinstance(x, pd.Timestamp):
        return x.strftime("%Y-%m-%d")
    return x


def _slice(st, year=None, category=None):
    d = st.df
    if year:
        d = d[d["year"] == int(year)]
    if category:
        d = d[d["category"].str.lower() == category.lower()]
    return d


def t_overview(st, year=None):
    d = _slice(st, year)
    return {"year": year or "tất cả", "from": st.date_min, "to": st.date_max, **A.summarize(d)}


def t_revenue_by_period(st, group="year", year=None):
    d = _slice(st, year)
    t = A.by_year(d) if group == "year" else A.by_quarter(d)
    keep = ["year"] if group == "year" else ["period"]
    return t[keep + ["sales", "orders", "aov", "profit"]]


def t_category_summary(st, level="category", year=None):
    t = A.by_category(_slice(st, year), level)
    return t[[level, "sales", "profit", "orders", "quantity"]]


def t_top_products(st, n=5, by="quantity", year=None, category=None):
    d = _slice(st, year, category)
    t = A.top_products(d, min(int(n), 20), by)
    return t[["product", "category", "price", "quantity", "sales", "profit", "orders"]]


def t_product_info(st, name):
    m = A.find_product(st.products["product"], name)
    if not m:
        return {"error": f"Không tìm thấy sản phẩm giống '{name}'"}
    if len(m) > 1 and m[0].lower() != name.lower():
        return {"matches": m, "note": "Có nhiều sản phẩm khớp, hãy hỏi người dùng chọn."}
    return st.products[st.products["product"] == m[0]].iloc[0].to_dict()


def t_recommend(st, name, n=5):
    m = A.find_product(st.products["product"], name)
    if not m:
        return {"error": f"Không tìm thấy sản phẩm giống '{name}'"}
    return {"product": m[0], "recommendations": st.recommend(m[0], min(int(n), 10))}


def t_churn_summary(st):
    c = st.customers
    lost = c[c["status"] == "Đã rời bỏ"]
    return {
        "rule": f"Khách không mua quá {st.churn_days} ngày = đã rời bỏ",
        "total_customers": len(c), "churned": len(lost),
        "churn_rate": len(lost) / len(c),
        "revenue_share_of_churned": lost["monetary"].sum() / c["monetary"].sum(),
        "by_rfm_segment": c["rfm_segment"].value_counts(),
        "high_risk_active": int(((c["risk"] == "Cao") & (c["status"] != "Đã rời bỏ")).sum()),
        "model_auc": st.model_info["auc"],
    }


def t_at_risk(st, n=5):
    c = st.customers
    c = c[(c["status"] != "Đã rời bỏ")].sort_values(["churn_prob", "monetary"], ascending=False)
    return c.head(min(int(n), 20))[["customer_id", "customer_name", "rfm_segment", "recency",
                                    "frequency", "monetary", "churn_prob"]]


def t_top_customers(st, n=5, by="monetary"):
    c = st.customers.sort_values(by, ascending=False).head(min(int(n), 20))
    return c[["customer_id", "customer_name", "frequency", "monetary", "profit", "rfm_segment"]]


def t_customer_info(st, query):
    c = st.customers
    m = c[(c["customer_id"].str.lower() == query.lower())
          | c["customer_name"].str.lower().str.contains(query.lower(), regex=False)]
    if m.empty:
        return {"error": f"Không tìm thấy khách '{query}'"}
    return m.head(3).drop(columns=["cluster"])


_YEAR = {"type": "integer", "description": "Năm (2014-2017). Bỏ trống = tất cả."}
_N = {"type": "integer", "description": "Số dòng, mặc định 5"}

TOOL_FUNCS = {
    "overview": t_overview, "revenue_by_period": t_revenue_by_period,
    "category_summary": t_category_summary, "top_products": t_top_products,
    "product_info": t_product_info, "recommend_products": t_recommend,
    "churn_summary": t_churn_summary, "at_risk_customers": t_at_risk,
    "top_customers": t_top_customers, "customer_info": t_customer_info,
}

TOOLS = [
    {"name": "overview", "description": "Tổng doanh thu, lợi nhuận, số đơn, số khách, giá trị đơn trung bình (theo năm hoặc toàn bộ).",
     "input_schema": {"type": "object", "properties": {"year": _YEAR}}},
    {"name": "revenue_by_period", "description": "Doanh thu, số đơn, giá trị đơn TB, lợi nhuận theo năm hoặc theo quý.",
     "input_schema": {"type": "object", "properties": {
         "group": {"type": "string", "enum": ["year", "quarter"]}, "year": _YEAR}}},
    {"name": "category_summary", "description": "Doanh thu/lợi nhuận theo danh mục (category) hoặc danh mục con (sub_category).",
     "input_schema": {"type": "object", "properties": {
         "level": {"type": "string", "enum": ["category", "sub_category"]}, "year": _YEAR}}},
    {"name": "top_products", "description": "Top sản phẩm theo số lượng bán (quantity), doanh thu (sales) hoặc lợi nhuận (profit); có kèm giá niêm yết.",
     "input_schema": {"type": "object", "properties": {
         "n": _N, "by": {"type": "string", "enum": ["quantity", "sales", "profit"]},
         "year": _YEAR, "category": {"type": "string", "description": "Furniture, Office Supplies hoặc Technology"}}}},
    {"name": "product_info", "description": "Thông tin 1 sản phẩm: giá, danh mục, số lượng đã bán, doanh thu, lợi nhuận. Tên có thể gõ gần đúng.",
     "input_schema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}},
    {"name": "recommend_products", "description": "Gợi ý sản phẩm khách thường mua cùng với một sản phẩm.",
     "input_schema": {"type": "object", "properties": {"name": {"type": "string"}, "n": _N}, "required": ["name"]}},
    {"name": "churn_summary", "description": "Tổng quan khách hàng rời bỏ: tỉ lệ, phân nhóm RFM, số khách nguy cơ cao.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "at_risk_customers", "description": "Danh sách khách đang hoạt động nhưng có xác suất rời bỏ cao nhất.",
     "input_schema": {"type": "object", "properties": {"n": _N}}},
    {"name": "top_customers", "description": "Top khách hàng theo tổng chi tiêu (monetary), số đơn (frequency) hoặc lợi nhuận (profit).",
     "input_schema": {"type": "object", "properties": {
         "n": _N, "by": {"type": "string", "enum": ["monetary", "frequency", "profit"]}}}},
    {"name": "customer_info", "description": "Tra cứu một khách theo mã hoặc tên: chi tiêu, số đơn, nhóm RFM, xác suất rời bỏ.",
     "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
]


def run_tool(st, name, args):
    try:
        return _py(TOOL_FUNCS[name](st, **(args or {})))
    except Exception as e:  # trả lỗi cho model thay vì làm sập app
        return {"error": f"{type(e).__name__}: {e}"}


# ----------------------------------------------------------------------------
# CHẾ ĐỘ 1: Claude + tool use
# ----------------------------------------------------------------------------
def ask_claude(st, question, history, api_key, model=DEFAULT_MODEL, max_steps=6):
    import anthropic  # import muộn để app vẫn chạy khi chưa cài SDK

    client = anthropic.Anthropic(api_key=api_key)
    msgs = [{"role": m["role"], "content": m["content"]} for m in history[-10:]]
    msgs.append({"role": "user", "content": question})
    trace = []
    for _ in range(max_steps):
        resp = client.messages.create(model=model, max_tokens=1024, system=SYSTEM,
                                      tools=TOOLS, messages=msgs)
        if resp.stop_reason != "tool_use":
            text = "".join(b.text for b in resp.content if b.type == "text")
            return text.strip() or "Mình chưa có câu trả lời phù hợp.", trace
        msgs.append({"role": "assistant", "content": resp.content})
        results = []
        for b in resp.content:
            if b.type == "tool_use":
                out = run_tool(st, b.name, b.input)
                trace.append({"tool": b.name, "args": b.input, "result": out})
                results.append({"type": "tool_result", "tool_use_id": b.id,
                                "content": json.dumps(out, ensure_ascii=False)})
        msgs.append({"role": "user", "content": results})
    return "Câu hỏi cần quá nhiều bước tra cứu, bạn thử hỏi cụ thể hơn nhé.", trace


# ----------------------------------------------------------------------------
# CHẾ ĐỘ 2: offline (nhận diện từ khóa, không cần API key)
# ----------------------------------------------------------------------------
def _usd(x):
    return f"${x:,.2f}"


def _mentioned_product(st, q):
    ql = q.lower()
    hits = [p for p in st.products["product"] if p.lower() in ql]
    return max(hits, key=len) if hits else None


def ask_offline(st, q):
    t, trace = q.lower(), []

    def call(tool, **kw):
        out = run_tool(st, tool, kw)
        trace.append({"tool": tool, "args": kw, "result": out})
        return out

    y = re.search(r"20\d\d", t)
    year = int(y.group()) if y else None
    prod = _mentioned_product(st, q)
    has = lambda pat: re.search(pat, t) is not None

    if has(r"khách") and has(r"nguy cơ|sắp rời"):
        s = call("at_risk_customers", n=5)
        return "Khách có nguy cơ rời bỏ cao nhất:\n" + "\n".join(
            f"- {r['customer_name']} ({r['customer_id']}): {r['churn_prob']:.0%}, "
            f"{r['recency']} ngày chưa mua" for r in s), trace

    if has(r"rời bỏ|churn|mất khách|bỏ đi"):
        s = call("churn_summary")
        seg = ", ".join(f"{k}: {v}" for k, v in s["by_rfm_segment"].items())
        return (f"{s['rule']}. Có **{s['churned']}/{s['total_customers']}** khách đã rời bỏ "
                f"({s['churn_rate']:.1%}), chiếm {s['revenue_share_of_churned']:.1%} doanh thu. "
                f"Phân nhóm RFM: {seg}. Còn {s['high_risk_active']} khách đang hoạt động nhưng nguy cơ cao."), trace

    if has(r"gợi ý|mua cùng|đi kèm|kèm theo|combo") and prod:
        s = call("recommend_products", name=prod, n=3)
        items = "; ".join(f"{r['product']} ({_usd(r['price'])})" for r in s["recommendations"])
        return f"Khách mua **{prod}** thường mua thêm: {items}.", trace

    if has(r"khách") and has(r"top|nhiều nhất|vip|chi tiêu|mua nhiều"):
        s = call("top_customers", n=5)
        return "Top khách hàng theo chi tiêu:\n" + "\n".join(
            f"- {r['customer_name']}: {_usd(r['monetary'])} ({r['frequency']} đơn)" for r in s), trace

    if has(r"quý|quarter"):
        s = call("revenue_by_period", group="quarter", year=year)
        return "Doanh thu theo quý:\n" + "\n".join(
            f"- {r['period']}: {_usd(r['sales'])} ({r['orders']} đơn)" for r in s), trace

    if has(r"danh mục|category|nhóm hàng|loại hàng"):
        s = call("category_summary", year=year)
        return "Doanh thu theo danh mục:\n" + "\n".join(
            f"- {r['category']}: {_usd(r['sales'])}, lợi nhuận {_usd(r['profit'])}" for r in s), trace

    if has(r"bán chạy|nhiều nhất|top|phổ biến"):
        by = "sales" if has(r"doanh thu") else "profit" if has(r"lợi nhuận") else "quantity"
        s = call("top_products", n=5, by=by, year=year)
        unit = {"quantity": "số lượng bán", "sales": "doanh thu", "profit": "lợi nhuận"}[by]
        lines = [f"- {r['product']}: giá {_usd(r['price'])}, "
                 f"{r['quantity']} cái, doanh thu {_usd(r['sales'])}" for r in s]
        return f"Top 5 sản phẩm theo {unit}:\n" + "\n".join(lines), trace

    if prod and has(r"giá|bao nhiêu|price|thông tin"):
        s = call("product_info", name=prod)
        return (f"**{s['product']}** ({s['category']}): giá khoảng {_usd(s['price'])}, "
                f"đã bán {s['quantity']} cái, doanh thu {_usd(s['sales'])}."), trace

    if has(r"năm|doanh thu|lợi nhuận|đơn hàng|tổng|trung bình|giá trị đơn"):
        if year or not has(r"theo năm"):
            s = call("overview", year=year)
            return (f"({s['year']}) Doanh thu {_usd(s['sales'])}, lợi nhuận {_usd(s['profit'])}, "
                    f"{s['orders']:,} đơn, giá trị đơn TB {_usd(s['aov'])}, {s['customers']} khách."), trace
        s = call("revenue_by_period", group="year")
        return "Doanh thu theo năm:\n" + "\n".join(
            f"- {r['year']}: {_usd(r['sales'])} ({r['orders']} đơn, TB {_usd(r['aov'])}/đơn)" for r in s), trace

    return ("Mình chưa hiểu câu hỏi (đang ở chế độ offline). Bạn thử: *sản phẩm bán chạy nhất*, "
            "*doanh thu theo quý 2017*, *khách nào sắp rời bỏ*, hoặc *gợi ý mua cùng [tên sản phẩm]*. "
            "Nhập API key để hỏi tự do hơn."), trace


def answer(st, question, history, api_key=None, model=DEFAULT_MODEL):
    """Trả về (câu trả lời, trace, chế độ)."""
    if api_key:
        try:
            text, trace = ask_claude(st, question, history, api_key, model)
            return text, trace, "claude"
        except Exception as e:
            text, trace = ask_offline(st, question)
            return f"{text}\n\n_(Không gọi được Claude: {type(e).__name__}. Đang dùng chế độ offline.)_", trace, "offline"
    text, trace = ask_offline(st, question)
    return text, trace, "offline"
