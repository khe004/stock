"""个股/指数卖 put（CSP）前向检验：用自己攒的期权链快照选合约、到期后按收盘价结算。

为什么需要它：yfinance 不给历史期权链，个股 CSP 没法像 ETF 策略那样回测。
``fetcher.update_option_snapshots`` 每天存一份 point-in-time 的 put 报价，这里负责：
1. ``annotate_quotes``：给每条报价算透明指标（DTE、下跌缓冲、BS delta、年化权利金、财报是否落在期内）；
2. ``pick_csp``：按**固定机械规则**每个标的每天选一张（默认 ~30 天、|Δ|≈0.25、以买价成交）；
3. ``settle_csp``：到期后用库内收盘价结算，算以担保本金为分母的单笔收益；
4. ``forward_summary``：汇总，并按指数 ETF / 个股分组——回答"个股高 IV 是否真给了更多 VRP"。

**故意不做综合打分排名**（PutFinder 那类"质量×适配×财报门"）：在积累到足够样本之前，
排名有没有加信息无从验证（决策 #3/#9）。等数据够了，可信的检验是"排名前 N vs 同日全部候选等权"。

诚实边界：
- 以**买价**成交、到期按收盘价现金结算——没有提前指派、没有滑点外的冲击成本、没有税。
- 每天都选一张会产生**重叠持仓**，日度样本高度自相关；``monthly_only=True`` 只取每月首个快照日，
  得到不重叠的月度序列，统计时以它为准。
- 卖 put 的胜率天然很高，**单看胜率没有意义**；要看最差单笔和"一次亏损吃掉几笔权利金"。
  前向样本没经历过崩盘之前，任何数字都系统性偏乐观。
"""

import math

import numpy as np
import pandas as pd

from quant.analysis.putwrite import bs_put_delta

DAYS_PER_YEAR = 365


def annotate_quotes(quotes: pd.DataFrame, rate: float = 0.0) -> pd.DataFrame:
    """给 ``store.load_option_quotes`` 的结果补透明指标列。

    - dte：快照日到到期日的日历天
    - buffer：下跌缓冲 = 1 − K/S（正数 = 虚值多少）
    - delta：BS delta（用该合约自身 IV，期限 dte/365）
    - prem_yield / ann_yield：买价 / K，及其按 365/dte 年化
    - earnings_in_window：下次财报是否落在到期日之前（含当天）
    """
    q = quotes.copy()
    if q.empty:
        return q
    snap = pd.to_datetime(q["snapshot_date"])
    exp = pd.to_datetime(q["expiration"])
    q["dte"] = (exp - snap).dt.days
    q["buffer"] = 1 - q["strike"] / q["spot"]
    q["delta"] = [
        bs_put_delta(s, k, d / DAYS_PER_YEAR, v, rate)
        if pd.notna(v) and v > 0 and d > 0 else np.nan
        for s, k, d, v in zip(q["spot"], q["strike"], q["dte"], q["iv"])
    ]
    q["prem_yield"] = q["bid"] / q["strike"]
    q["ann_yield"] = q["prem_yield"] * DAYS_PER_YEAR / q["dte"].where(q["dte"] > 0)
    earn = pd.to_datetime(q["next_earnings"], errors="coerce")
    q["earnings_in_window"] = earn.notna() & (earn <= exp)
    return q


def pick_csp(annotated: pd.DataFrame, target_dte: int = 30, dte_range: tuple[int, int] = (20, 45),
             target_delta: float = 0.25, min_bid: float = 0.05) -> pd.DataFrame:
    """每个 (快照日, 标的) 按机械规则选一张 put：

    1. 到期日：dte 落在 dte_range 内、离 target_dte 最近的那个；
    2. 行权价：该到期日里 bid ≥ min_bid 且有 IV 的合约中，|delta| 离 target_delta 最近的那个。
    """
    q = annotated
    if q.empty:
        return q
    q = q[(q["dte"] >= dte_range[0]) & (q["dte"] <= dte_range[1])
          & (q["bid"] >= min_bid) & q["delta"].notna()].copy()
    if q.empty:
        return q
    q["_dte_gap"] = (q["dte"] - target_dte).abs()
    best_exp = q.groupby(["snapshot_date", "symbol"])["_dte_gap"].transform("min")
    q = q[q["_dte_gap"] == best_exp]
    # 同等远近的两个到期日取较早的那个，保证每 (日, 标的) 只剩一个到期日
    first_exp = q.groupby(["snapshot_date", "symbol"])["expiration"].transform("min")
    q = q[q["expiration"] == first_exp].copy()
    q["_delta_gap"] = (q["delta"].abs() - target_delta).abs()
    idx = q.groupby(["snapshot_date", "symbol"])["_delta_gap"].idxmin()
    return q.loc[idx].drop(columns=["_dte_gap", "_delta_gap"]).reset_index(drop=True)


def settle_csp(picks: pd.DataFrame, closes: dict[str, pd.Series]) -> pd.DataFrame:
    """到期结算：S_T = 到期日（或之前最近一个交易日）的收盘价。

    库内行情还没覆盖到期日的合约 status='open'（未结算）。收益以担保本金 K 为分母：
    ret = (bid − max(K − S_T, 0)) / K；不含担保现金利息（与合成指数回测的 cycle 口径一致）。
    """
    if picks.empty:
        return picks.assign(status=[], spot_end=[], payoff_pct=[], ret=[], assigned=[])
    out = picks.copy()
    status, spot_end, payoff_pct, ret = [], [], [], []
    for _, r in out.iterrows():
        c = closes.get(r["symbol"])
        exp = pd.Timestamp(r["expiration"])
        if c is None or c.empty or c.index.max() < exp:
            status.append("open")
            spot_end.append(np.nan)
            payoff_pct.append(np.nan)
            ret.append(np.nan)
            continue
        s_t = float(c.loc[:exp].iloc[-1])
        pay = max(r["strike"] - s_t, 0.0) / r["strike"]
        status.append("settled")
        spot_end.append(s_t)
        payoff_pct.append(pay)
        ret.append(r["prem_yield"] - pay)
    out["status"] = status
    out["spot_end"] = spot_end
    out["payoff_pct"] = payoff_pct
    out["ret"] = ret
    out["assigned"] = out["payoff_pct"] > 0
    return out


def monthly_first(df: pd.DataFrame) -> pd.DataFrame:
    """只保留每个日历月第一个快照日的记录 → 不重叠的月度样本。"""
    if df.empty:
        return df
    dates = pd.to_datetime(df["snapshot_date"])
    first = dates.groupby(dates.dt.to_period("M")).transform("min")
    return df[dates == first]


def forward_summary(settled: pd.DataFrame, index_symbols: set[str] | None = None) -> pd.DataFrame:
    """按分组汇总已结算的单笔：笔数/胜率/被行权率/平均权利金/平均收益/最差/最差吃掉几笔权利金。

    index_symbols 给出时多出「指数 ETF」与「个股」两行，外加「全部」。
    """
    s = settled[settled["status"] == "settled"] if "status" in settled else settled
    if s.empty:
        return pd.DataFrame()
    groups = {"全部": s}
    if index_symbols:
        is_idx = s["symbol"].isin(index_symbols)
        groups["指数 ETF"] = s[is_idx]
        groups["个股"] = s[~is_idx]
    rows = []
    for name, g in groups.items():
        if g.empty:
            continue
        avg_prem = float(g["prem_yield"].mean())
        worst = float(g["ret"].min())
        rows.append({
            "分组": name,
            "笔数": int(len(g)),
            "标的数": int(g["symbol"].nunique()),
            "胜率": float((g["ret"] > 0).mean()),
            "被行权率": float(g["assigned"].mean()),
            "平均权利金": avg_prem,
            "平均单笔收益": float(g["ret"].mean()),
            "最差单笔": worst,
            "最差≈几笔权利金": abs(worst) / avg_prem if avg_prem > 0 and worst < 0 else math.nan,
        })
    return pd.DataFrame(rows)


# ---------- 远期 put 观测（>1 年到期，2026-10-15 起）----------
# 只观测不出信号：看"愿意在跌 X% 后接货、提前一两年收多少钱"，配上标的自身历史里
# 同样期限跌破盈亏平衡的频率当参照。远期合约要一年以上才到期，前向结算短期内不会有结果。

def leaps_metrics(annotated: pd.DataFrame, min_dte: int = 365) -> pd.DataFrame:
    """筛出 dte ≥ min_dte 的报价，补中间价、买卖价差、盈亏平衡价与盈亏平衡跌幅。

    - be_buffer：到期时标的要比现价跌超过这个比例，卖方才开始亏（= 1 − (K − 买价)/S）
    - spread：(卖价 − 买价) / 中间价，远期合约流动性差，价差大时买价成交本身就是让利
    """
    q = annotated[annotated["dte"] >= min_dte].copy() if not annotated.empty else annotated.copy()
    if q.empty:
        return q
    ok = (q["bid"] > 0) & (q["ask"] > 0)
    q["mid"] = ((q["bid"] + q["ask"]) / 2).where(ok)
    q["spread"] = ((q["ask"] - q["bid"]) / q["mid"]).where(ok)
    q["breakeven"] = q["strike"] - q["bid"]
    q["be_buffer"] = 1 - q["breakeven"] / q["spot"]
    return q


def leaps_grid(leaps: pd.DataFrame, expiration: str,
               buffers: tuple[float, ...] = (0.2, 0.3, 0.4, 0.5)) -> pd.DataFrame:
    """指定到期日下，每个标的在各目标下跌缓冲处取行权价最接近的那张（要求买价 > 0）。

    同一合约若同时最接近两个目标（行权价稀疏）只保留一次。"""
    q = leaps[(leaps["expiration"] == expiration) & (leaps["bid"] > 0)]
    rows = []
    for sym, g in q.groupby("symbol"):
        seen = set()
        for b in buffers:
            r = g.loc[(g["buffer"] - b).abs().idxmin()]
            if abs(r["buffer"] - b) > 0.05 or r["strike"] in seen:
                continue
            seen.add(r["strike"])
            rows.append({**r.to_dict(), "target": b})
    return pd.DataFrame(rows)


def track_leaps(leaps: pd.DataFrame, expiration: str, closes: dict[str, pd.Series],
                buffer: float = 0.3, entry_date: str | None = None) -> pd.DataFrame:
    """假设首个快照日（或 ``entry_date`` 起的首个快照日）按 ``buffer`` 卖出一张，逐日跟踪这张合约的价格。

    - 股价跌破行权价后合约变实值也照样跟踪（采集区间上限因此放到现价的 1.6 倍）。
    - 拆股/合股后行权价按比例换算：快照存的 spot 是当时的原始价，``closes`` 是库里复权后的收盘，
      两者之比就是当日之后发生的拆股倍数；价格统一折回首日口径，倍数才可比。
    - ``multiple`` = 当日中间价 / 首日中间价：put 涨到卖出价几倍，浮亏就是权利金的（倍数−1）倍。
    """
    q = leaps[(leaps["expiration"] == expiration) & leaps["mid"].notna()]
    if entry_date is not None:
        q = q[q["snapshot_date"] >= entry_date]
    if q.empty:
        return pd.DataFrame()
    first_day = q["snapshot_date"].min()
    picks = leaps_grid(q[q["snapshot_date"] == first_day], expiration, buffers=(buffer,))
    rows = []
    for _, p in picks.iterrows():
        sym, close = p["symbol"], closes.get(p["symbol"])
        if close is None or close.empty:
            continue
        close = close.copy()
        close.index = pd.DatetimeIndex(close.index).strftime("%Y-%m-%d")

        def factor(day: str, spot: float) -> float:
            c = close.get(day)
            if c is None or pd.isna(c) or c <= 0:
                return float("nan")
            r = spot / c
            return 1.0 if abs(r - 1) < 0.05 else r

        f0 = factor(first_day, p["spot"])
        for day, g in q[q["symbol"] == sym].groupby("snapshot_date"):
            f = factor(day, g["spot"].iloc[0])
            k = p["strike"] * f / f0
            near = g.loc[(g["strike"] - k).abs().idxmin()]
            if abs(near["strike"] / k - 1) > 0.01:
                continue
            scale = f0 / f
            rows.append({"snapshot_date": day, "symbol": sym, "strike0": p["strike"],
                         "spot": near["spot"] * scale, "mid": near["mid"] * scale,
                         "spot_chg": near["spot"] * scale / p["spot"] - 1,
                         "multiple": near["mid"] * scale / p["mid"]})
    return pd.DataFrame(rows)


STRESS_RULES = {
    "A": "倒挂开始",
    "B": "倒挂解除",
    "C": "VIX≥30",
    "D": "见顶回落",
}


def vix_stress_events(vix: pd.Series, vix3m: pd.Series, panic_level: float = 30.0) -> list[dict]:
    """四条当天收盘即可判断的恐慌规则，各自独立去重（连续满足只算第一天，解除后再满足算新的一次）：

    - A 倒挂开始：VIX ≥ VIX3M
    - B 倒挂解除：过去 20 个交易日内倒挂过，VIX/VIX3M 回到 0.95 以下
    - C VIX 首次 ≥ panic_level
    - D 见顶回落：10 日内 VIX 最高到过 25 以上，当天已比该高点低 20%

    2007 年以来回测（QQQ 前瞻，见 CLAUDE.md 卖 put 研究 (c)）：四条的平均结果都与「任意一天」接近，
    没有一条能可靠抓底；2026-11 那轮 B/D（11-09/10）反而最早、之后又跌 10%，C（11-20）碰巧是底。
    所以它们是**分批的时点**，不是择时信号。"""
    df = pd.DataFrame({"vix": vix, "v3": vix3m}).dropna()
    ratio = df["vix"] / df["v3"]
    inv = ratio >= 1
    vmax10 = df["vix"].rolling(10, min_periods=1).max()
    conds = {
        "A": inv,
        "B": inv.rolling(20, min_periods=1).max().astype(bool) & (ratio < 0.95),
        "C": df["vix"] >= panic_level,
        "D": (vmax10 >= 25) & (df["vix"] <= 0.8 * vmax10),
    }
    out = []
    for rule, hit in conds.items():
        start = hit & ~hit.shift(1, fill_value=False)
        for ts in df.index[start]:
            v, v3, r, m = df.at[ts, "vix"], df.at[ts, "v3"], ratio[ts], vmax10[ts]
            reason = {
                "A": f"倒挂开始：VIX {v:.1f} ≥ VIX3M {v3:.1f}",
                "B": f"倒挂解除：VIX/VIX3M 回到 {r:.2f}（20 天内倒挂过）",
                "C": f"VIX 首次 ≥ {panic_level:g}（{v:.1f}）",
                "D": f"VIX 见顶回落：10 天内最高 {m:.1f}，现 {v:.1f}（回落 {1 - v / m:.0%}）",
            }[rule]
            out.append({"rule": rule, "date": pd.Timestamp(ts).strftime("%Y-%m-%d"), "reason": reason})
    return sorted(out, key=lambda e: (e["date"], e["rule"]))


def stress_event_trades(leaps: pd.DataFrame, events: list[dict], closes: dict[str, pd.Series],
                        buffer: float = 0.3, target_days: int = 450) -> pd.DataFrame:
    """每个恐慌触发日假想卖出一张远期 put（各标的约 ``buffer`` 缓冲、到期最接近 ``target_days`` 天），
    跟踪到最新快照：卖方盈亏 = 1 − 倍数（以权利金为单位），最高倍数 = 期间最大浮亏。

    这是攒样本用的固定规则，不是信号：触发日不是恐慌顶点（2026-11-05 倒挂后又跌了两周）。
    同一天多条规则同时触发时，交易相同、各记一次。"""
    rows = []
    for ev in events:
        day = leaps.loc[leaps["snapshot_date"] >= ev["date"], "snapshot_date"]
        if day.empty:
            continue
        d0 = day.min()
        cur = leaps[(leaps["snapshot_date"] == d0) & leaps["mid"].notna()]
        for sym, g in cur.groupby("symbol"):
            exp = g.loc[(g["dte"] - target_days).abs().idxmin(), "expiration"]
            t = track_leaps(leaps[leaps["symbol"] == sym], exp, closes, buffer, entry_date=d0)
            if t.empty:
                continue
            t = t.set_index("snapshot_date")
            rows.append({"规则": ev.get("rule", ""), "触发日": ev["date"], "触发原因": ev["reason"], "卖出日": t.index[0],
                         "标的": sym, "到期": exp, "行权价": t["strike0"].iloc[0], "卖出价": t["mid"].iloc[0],
                         "最高倍数": t["multiple"].max(), "最高日": t["multiple"].idxmax(),
                         "最新倍数": t["multiple"].iloc[-1], "卖方盈亏": 1 - t["multiple"].iloc[-1],
                         "股价变化": t["spot_chg"].iloc[-1], "最新日": t.index[-1],
                         # 年化 = 权利金 / 行权价 × 365 / 剩余天数：剩下的钱还值不值得继续扛到期
                         "卖出时年化": _ann(t["mid"].iloc[0], t["strike0"].iloc[0], t.index[0], exp),
                         "剩余年化": _ann(t["mid"].iloc[-1], t["strike0"].iloc[0], t.index[-1], exp)})
    return pd.DataFrame(rows)


def _ann(premium: float, strike: float, day: str, expiration: str) -> float:
    days = (pd.Timestamp(expiration) - pd.Timestamp(day)).days
    return premium / strike * DAYS_PER_YEAR / days if days > 0 and strike > 0 else float("nan")


def should_consider_closing(remaining_ann: float, entry_ann: float) -> bool:
    """剩余年化不到卖出时的一半 → 大部分权利金已到手，剩下的钱不多、尾部风险却没少。

    不拿现金利率比：用户以 margin 额度担保（不计息、SGOV 照拿利息），现金利率不是机会成本；
    而且 QQQ 30% 缓冲的远期 put 卖出当天年化就低于短债利率，那样比会永远提示。"""
    return bool(remaining_ann < entry_ann / 2)


MIN_INDEPENDENT_WINDOWS = 3   # 历史长度不足 3 个期限时，历史频率没有参考意义


def historical_put_outcome(close: pd.Series, horizon_days: int, moneyness: float,
                           premium: float) -> dict:
    """把这张 put 放回标的自己的历史：任一天起卖出、持有 horizon_days 个日历天到期，结果如何。

    moneyness = 行权价/现价，premium = 买价/现价（都按"现价 = 1"归一）。返回：
    - itm：到期跌破行权价的比例；breach：跌破盈亏平衡（真正亏钱）的比例
    - payout：到期平均赔付（占卖出时现价）——与 premium 对比就是"历史上这份保险收贵了还是便宜了"
    - starts：起点数；windows：独立窗口数 ≈ 历史长度/期限（窗口高度重叠，它才是真实样本量）
    历史不足 MIN_INDEPENDENT_WINDOWS 个期限时比例均为 nan。用原始收盘（拆股已复权），与到期结算口径一致。

    注意：这些标的大多是**事后看涨得最好的**那批，历史漂移偏高 → 历史赔付系统性偏低、卖方显得更划算。
    """
    s = close.dropna()
    out = {"itm": math.nan, "breach": math.nan, "payout": math.nan, "starts": 0, "windows": 0.0}
    if s.empty:
        return out
    span = (s.index[-1] - s.index[0]).days
    out["windows"] = span / horizon_days
    if out["windows"] < MIN_INDEPENDENT_WINDOWS:
        return out
    target = s.index + pd.Timedelta(days=horizon_days)
    valid = target <= s.index[-1]
    end = pd.Series(s.reindex(target[valid], method="ffill").to_numpy(), index=s.index[valid])
    rel = end / s[valid]
    out.update({
        "itm": float((rel < moneyness).mean()),
        "breach": float((rel < moneyness - premium).mean()),
        "payout": float((moneyness - rel).clip(lower=0).mean()),
        "starts": int(valid.sum()),
    })
    return out
