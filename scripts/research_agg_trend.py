#!/usr/bin/env python3
"""研究：aggressive_mom 加 200 日均线趋势过滤，能否改善整体结果（仅研究，不改实盘）。结论见 CLAUDE.md 决策 #14。

用法（仓库根目录）：.venv/bin/python scripts/research_agg_trend.py [截止日 YYYY-MM-DD]
不给截止日就用库里 QQQ 的最新行情日。跑一次约 2–3 分钟。

**待复核**：2026-11-21 否决时本轮回撤（2026-10-06 起）还没结束，B/C 在本轮的优势只算到 11-20。
收到日报「✅ QQQ … 本轮回撤结束」时重跑一次，看「QQQ 回撤≥15% 各段」里 2026-10-06 那一段的
「峰→收复」一行——V 形反弹的话优势可能缩小甚至反转（2018/2020/2025 都是这样）。

预先登记的三个变体（参数不调，SMA=200 取文献惯例）：
  A 月度过滤   : 月初调仓时，动量第一名若在 200 日线下 → 改持防守（TLT 正动量否则 BIL）
  B 日线离场   : A + 月内任一天收盘跌破 200 日线 → 次日离场进防守，等下个月初再评估
  C 日线进出   : A + 月内跌破离场、重新站上 200 日线 → 次日回到本月动量第一名
执行：决策用当日收盘数据，**次日收盘成交**（lag=1；日报 14:00 PT 收盘后才发出）。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import run_daily  # noqa: E402
from quant.analysis.correlation import monthly_rebalanced_portfolio  # noqa: E402
from quant.analysis.robustness import equal_weight_equity, tranched_equity  # noqa: E402
from quant.backtest.engine import run_portfolio_backtest, run_smart_dca_backtest  # noqa: E402
from quant.config import load_config  # noqa: E402
from quant.data import store  # noqa: E402
from quant.strategies.base import BUY, SELL, Signal, month_anchors, price_series  # noqa: E402
from quant.strategies.selectors import momentum_return  # noqa: E402

cfg = load_config(); conn = store.connect(cfg.db_path); I = 10000.0
P = dict(cfg.enabled_strategies())
END = sys.argv[1] if len(sys.argv) > 1 else store.load_prices(conn, "QQQ").index[-1].strftime("%Y-%m-%d")
print(f"截止日 {END}")
OFFSETS = (0, 5, 10, 15)


def load(ss):
    px = {s: store.load_prices(conn, s) for s in ss}
    return {s: d.loc[:END] for s, d in px.items() if not d.empty}


class TrendAgg:
    def __init__(self, mode="base", sma=200, lag=1, offset=0, lookback=252, skip=21,
                 safe=("TLT",), cash="BIL"):
        self.mode, self.sma, self.lag, self.offset = mode, sma, lag, offset
        self.lookback, self.skip, self.safe, self.cash = lookback, skip, list(safe), cash
        self.decisions = []

    def _defense(self, ts, mom, adj, safe):
        row = mom.loc[ts]
        ok = [s for s in safe if pd.notna(row.get(s)) and row[s] > 0]
        if ok:
            return max(ok, key=lambda s: row[s])
        if self.cash in adj and pd.notna(adj.at[ts, self.cash]):
            return self.cash
        return None

    def generate(self, prices):
        safe = [s for s in self.safe if s in prices]
        offense = [s for s in prices if s not in set(self.safe) | {self.cash}]
        adj = pd.DataFrame({s: price_series(df) for s, df in prices.items()}).sort_index()
        mom = momentum_return(adj, self.lookback, self.skip)
        above = adj > adj.rolling(self.sma, min_periods=self.sma).mean()
        idx = adj.index
        anchors = set(month_anchors(idx, self.offset))
        held = pick = None
        started = False
        dec = []
        for i, ts in enumerate(idx):
            if ts in anchors:
                row = mom.loc[ts]
                off = row[[s for s in offense if pd.notna(row.get(s))]].sort_values(ascending=False)
                if off.empty:
                    continue
                started = True
                pick = off.index[0] if off.iloc[0] > 0 else None
                if pick is not None and (self.mode == "base" or above.at[ts, pick]):
                    target = pick
                else:
                    target = self._defense(ts, mom, adj, safe)
                kind = "anchor"
            elif started and pick is not None and self.mode in ("daily_exit", "daily_switch"):
                ok = bool(above.at[ts, pick])
                if held == pick and not ok:
                    target, kind = self._defense(ts, mom, adj, safe), "exit"
                elif self.mode == "daily_switch" and held != pick and ok:
                    target, kind = pick, "reentry"
                else:
                    continue
            else:
                continue
            if target != held:
                dec.append((i, held, target, kind))
                held = target
        self.decisions = [(idx[i], o, n, k) for i, o, n, k in dec]
        sigs = []
        for i, old, new, _ in dec:
            j = i + self.lag
            if j >= len(idx):
                continue
            d = idx[j].strftime("%Y-%m-%d")
            if old:
                sigs.append(Signal(d, old, "agg", SELL, 0.0, 0.0, ""))
            if new:
                sigs.append(Signal(d, new, "agg", BUY, 0.0, 0.0, ""))
        return sigs


AGG_PX = load(run_daily._strategy_symbols(cfg, P["aggressive_mom"]))


def agg_equity(mode, sma=200, lag=1):
    eqs, decs = [], []
    for o in OFFSETS:
        st = TrendAgg(mode, sma, lag, o)
        sigs = st.generate(AGG_PX)
        eqs.append(run_portfolio_backtest(AGG_PX, sigs, "agg", I / len(OFFSETS), cfg.cost_bps).equity)
        decs.append(st.decisions)
    return pd.concat(eqs, axis=1).ffill().sum(axis=1).dropna(), decs


def stats(x):
    x = x.dropna(); e = (1 + x).cumprod(); y = len(x) / 252
    vol = x.std() * np.sqrt(252); cagr = e.iloc[-1] ** (1 / y) - 1; dd = (e / e.cummax() - 1).min()
    return f"{e.iloc[-1]-1:+7.0%} {cagr:+6.1%} {dd:+7.1%} {x.mean()*252/vol:5.2f} {cagr/-dd:5.2f}"


# ── 0. 校验：base/lag0 必须与平台 aggressive_mom 错峰口径逐日一致 ─────────────
plat = tranched_equity("aggressive_mom", P["aggressive_mom"], AGG_PX, AGG_PX, I, cfg.cost_bps)
mine, _ = agg_equity("base", lag=0)
diff = (plat / mine.reindex(plat.index) - 1).abs().max()
print(f"[校验] base/lag0 vs 平台 aggressive_mom 错峰：最大相对偏差 {diff:.2e}")

V = {
    "现行(当日收盘,平台口径)": ("base", 200, 0),
    "现行(次日收盘)": ("base", 200, 1),
    "A 月度过滤": ("monthly", 200, 1),
    "B 日线离场·月初回补": ("daily_exit", 200, 1),
    "C 日线进出": ("daily_switch", 200, 1),
}
EQ, DEC = {}, {}
for k, (m, s, l) in V.items():
    EQ[k], DEC[k] = agg_equity(m, s, l)
R = pd.DataFrame({k: v.pct_change() for k, v in EQ.items()})
pool = {s for s in AGG_PX if s not in {"TLT", "BIL"}}
R["成长池等权(买入持有)"] = equal_weight_equity(AGG_PX, I, pool, cfg.cost_bps).pct_change()
for s in ("QQQ", "SPY"):
    d = load([s])[s]; R[f"{s} 长持"] = price_series(d).pct_change()

segs = [("全程 2007~2026", "2007-03-07", END), ("保留段 2007~2014", "2007-03-07", "2014-12-31"),
        ("2015~2020", "2015-01-01", "2020-12-31"), ("2021~2026", "2021-01-01", END)]
print("\n######## 单策略 aggressive_mom（4 tranche 错峰）")
for label, a, b in segs:
    print(f"\n== {label:22s}   总收益   年化    回撤  夏普 Calmar")
    for c in R.columns:
        print(f"{c:24s} {stats(R[c].loc[a:b])}")

# 换手：每年平均换仓次数（单 tranche 平均）
print("\n== 每年平均决策次数（单个 tranche 平均）/ 月内离场次数 / 月内回补次数")
yrs = (pd.Timestamp(END) - pd.Timestamp("2007-03-07")).days / 365.25
for k in V:
    allk = [d for t in DEC[k] for d in t if d[0] >= pd.Timestamp("2007-03-07")]
    n = len(allk) / len(OFFSETS)
    ex = sum(1 for d in allk if d[3] == "exit") / len(OFFSETS)
    re = sum(1 for d in allk if d[3] == "reentry") / len(OFFSETS)
    print(f"{k:24s} {n/yrs:5.1f}/年   离场 {ex:5.1f}   回补 {re:5.1f}")

# ── QQQ 回撤 ≥15% 的各段：峰→谷，峰→收复（或至今）─────────────────────────
q = price_series(load(["QQQ"])["QQQ"]).loc["2007-03-07":]
qc = load(["QQQ"])["QQQ"]["close"].loc["2007-03-07":]
eid = (qc >= qc.cummax()).cumsum()
eps = []
for _, g in qc.groupby(eid):
    dd = g / g.iloc[0] - 1
    if dd.min() <= -0.15:
        t = dd.idxmin(); nxt = qc.index[qc.index.get_loc(g.index[-1]) + 1] if g.index[-1] != qc.index[-1] else None
        eps.append((g.index[0], t, nxt, dd.min()))
cols = ["现行(次日收盘)", "A 月度过滤", "B 日线离场·月初回补", "C 日线进出", "QQQ 长持"]
print("\n######## QQQ 回撤≥15% 各段（左：峰→谷；右：峰→QQQ 收复新高或至今）")
print(f"{'段':28s}" + "".join(f"{c[:10]:>12s}" for c in cols))
for p, t, r, d in eps:
    def ret(a, b):
        return [(1 + R[c].loc[a:b].iloc[1:].fillna(0)).prod() - 1 for c in cols]
    a = ret(p, t); b = ret(p, r if r is not None else END)
    print(f"{p:%Y-%m-%d}→{t:%Y-%m-%d} ({d:+.0%})  " + "".join(f"{x:+12.1%}" for x in a))
    print(f"{'  峰→' + (f'{r:%Y-%m-%d}' if r is not None else '至今'):28s}" + "".join(f"{x:+12.1%}" for x in b))

# ── SMA 长度敏感性（只看是否悬崖，不据此选参）───────────────────────────────
print("\n######## SMA 长度敏感性（次日收盘）  全程 / 保留段 / 2015~2026 的 夏普·Calmar")
for m in ("monthly", "daily_exit", "daily_switch"):
    for s in (150, 200, 250):
        e, _ = agg_equity(m, s, 1); x = e.pct_change()
        out = []
        for label, a, b in [segs[0], segs[1], ("", "2015-01-01", END)]:
            z = stats(x.loc[a:b]).split(); out.append(f"{z[3]}/{z[4]}")
        print(f"{m:13s} SMA{s}: " + "  ".join(out))

# ── 模型组合：把 aggressive 腿替换成变体 ──────────────────────────────────
L = {}
for n in ("low_vol", "canary_mom"):
    px = load(run_daily._strategy_symbols(cfg, P[n]))
    L[n] = tranched_equity(n, P[n], px, px, I, cfg.cost_bps).pct_change()
p = P["smart_dca"]; spy = load(["SPY"])["SPY"]
L["smart_dca"] = run_smart_dca_backtest(spy, p.get("fast", 20), p.get("slow", 60), I, cfg.cost_bps).equity.pct_change()
L["DBMF"] = price_series(load(["DBMF"])["DBMF"]).pct_change()
L = pd.DataFrame(L)
st0 = max(max(L[c].first_valid_index() for c in ("low_vol", "canary_mom", "smart_dca")),
          R["现行(次日收盘)"].first_valid_index())


def port(agg_col, extra=(), start=st0):
    df = L[["low_vol", "canary_mom", "smart_dca", *extra]].join(R[agg_col].rename("agg"))
    return monthly_rebalanced_portfolio(df.loc[start:].fillna(0), I, cfg.cost_bps)[0].pct_change()


M = pd.DataFrame({k: port(k) for k in V})
print("\n######## 4 腿模型组合（月度再平衡可执行口径），aggressive 腿替换为各变体")
for label, a, b in [("2008 危机 峰→谷", "2007-10-09", "2009-03-09")] + segs:
    print(f"\n== {label:22s}   总收益   年化    回撤  夏普 Calmar")
    for c in M.columns:
        print(f"{c:24s} {stats(M[c].loc[a:b])}")
    print(f"{'(SPY 长持)':24s} {stats(R['SPY 长持'].loc[a:b])}")
d0 = L["DBMF"].first_valid_index()
F = pd.DataFrame({k: port(k, ("DBMF",), d0) for k in V})
print(f"\n== 5 腿含 DBMF（{d0:%Y-%m} 起）   总收益   年化    回撤  夏普 Calmar")
for c in F.columns:
    print(f"{c:24s} {stats(F[c])}")
print(f"\n== 本轮 2026-10-06→{END}（5 腿）")
for c in F.columns:
    print(f"{c:24s} {(1 + F[c].loc['2026-10-06':END].iloc[1:]).prod() - 1:+.1%}")

# ── 本轮细节：变体 B/C 在 10~11 月的决策 ─────────────────────────────────
print("\n######## 2026-09 起的决策（offset=0 那一档）")
for k in ("现行(次日收盘)", "A 月度过滤", "B 日线离场·月初回补", "C 日线进出"):
    for d in DEC[k][0]:
        if d[0] >= pd.Timestamp("2026-06-01"):
            print(f"{k:24s} {d[0]:%Y-%m-%d} {d[1]}→{d[2]} ({d[3]})")
smh = price_series(AGG_PX["SMH"]); sma = smh.rolling(200).mean()
x = pd.DataFrame({"SMH": smh, "SMA200": sma}).loc["2026-10-01":END]
cross = x[(x.SMH < x.SMA200)].index
print("SMH 首次收盘跌破 200 日线：", cross[0].date() if len(cross) else "无",
      f"；当日距 10-06 高点 {smh.loc[cross[0]] / smh.loc['2026-10-06'] - 1:+.1%}" if len(cross) else "")
print(x.iloc[::5].round(1).to_string())

# ── 去掉本轮（触发这次研究的事件）后的口径 ────────────────────────────────
print("\n######## 截至 2026-10-05（剔除本轮回撤，避免'因为刚发生才去测'的选择偏差）")
X = "2026-10-05"
for label, a, b in [("全程 2007~2026-10", "2007-03-07", X), ("2015~2026-10", "2015-01-01", X),
                    ("2021~2026-10", "2021-01-01", X)]:
    print(f"\n== 单策略 {label:18s} 总收益   年化    回撤  夏普 Calmar")
    for c in list(V) + ["成长池等权(买入持有)"]:
        print(f"{c:24s} {stats(R[c].loc[a:b])}")
    print(f"== 4 腿组合 {label}")
    for c in M.columns:
        print(f"{c:24s} {stats(M[c].loc[a:b])}")
print(f"\n== 5 腿含 DBMF 2019-05~{X}")
for c in F.columns:
    print(f"{c:24s} {stats(F[c].loc[:X])}")
