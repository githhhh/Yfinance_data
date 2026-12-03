"""
52周新高筛选器 (周线级别)
使用 TradingView-Screener 筛选:
  - 今日最高价 >= 52周最高价 (即创出52周新高)
  - 价格 >= 15
  - 仅美股普通股（排除 OTC / 优先股 / 基金）
  - 所有行情数据均为周线级别 (|1W)
"""

from stage2_screener import load_whitelist


def run_screener(min_price=15, limit=200, output_file="us/52wk_new_high_results.csv", verbose=True):
    """
    统一外部调用入口。
    Returns: (total_count, dataframe, tickers_list)
    """
    count, df = screen_52wk_new_high(min_price, limit, output_file, verbose)
    tickers_list = []
    if not df.empty and 'ticker' in df.columns:
        # ticker field is typically 'EXCHANGE:SYMBOL', we extract the 'SYMBOL'
        tickers_list = df['ticker'].apply(lambda x: x.split(':')[-1] if isinstance(x, str) and ':' in x else x).tolist()
    return count, df, tickers_list


def screen_52wk_new_high(min_price=15, limit=200, output_file="us/52wk_new_high_results.csv", verbose=True):
    """
    筛选今日创出52周新高且价格 >= min_price 的美股
    """
    if verbose:
        print("=" * 60)
        print("筛选条件:")
        print(f"  - 今日最高价 >= 52周最高价 (52-Week New High)")
        print(f"  - 价格 >= ${min_price}")
        print("  - 仅美股普通股（排除 OTC / 优先股 / 基金）")
        print("=" * 60)

    from tradingview_screener import Query, col

    count, df = (
        Query()
        .select(
            'name',
            'relative_volume_10d_calc|1W',
            'earnings_per_share_diluted_yoy_growth_fq',
            'close',
            'open|1W',
            'high|1W',
            'low|1W',
            'volume|1W',
            'market_cap_basic',
            'price_52_week_high',
            'High.All',
            'change|1W',
            'sector',
            'industry',
        )
        .where(
            col('exchange').isin(['AMEX', 'CBOE', 'NASDAQ', 'NYSE']),
            col('is_primary') == True,
            col('typespecs').has('common'),
            col('typespecs').has_none_of('preferred'),
            col('type').isin(['stock', 'dr']),
            col('close') >= min_price,
            col('active_symbol') == True,
            col('price_52_week_high') <= 'high',
        )
        .order_by('relative_volume_10d_calc|1W', ascending=False)
        .limit(limit)
        .set_markets('america')
        .get_scanner_data()
    )

    if verbose:
        print(f"\n总共找到 {count} 只符合条件的股票，返回 {len(df)} 只\n")

    if count and df.empty:
        raise RuntimeError("Screener returned a positive count without rows")
    if 'name' in df.columns:
        df = df.rename(columns={
            'name': 'code',
            'earnings_per_share_diluted_yoy_growth_fq': 'eps_growth',
            'relative_volume_10d_calc|1W': 'vol_ratio_1w'
        })
    if df.empty and not count:
        # A successful zero-result query still has a stable CSV schema.
        df = df.reindex(columns=["ticker","code","vol_ratio_1w","eps_growth","close","open|1W","high|1W","low|1W","volume|1W","market_cap_basic","price_52_week_high","High.All","change|1W","sector","industry"])
    if not df.empty:
            
        df_display = df.rename(columns={
            'code': '代码',
            'vol_ratio_1w': '周相对成交量',
            'eps_growth': 'EPS季度同比(%)',
            'close': '价格',
            'open|1W': '周开盘',
            'high|1W': '周最高',
            'low|1W': '周最低',
            'volume|1W': '周成交量',
            'market_cap_basic': '市值',
            'price_52_week_high': '52周最高',
            'High.All': '历史最高',
            'change|1W': '周涨跌幅(%)',
            'sector': '板块',
            'industry': '子行业',
        })
        if verbose:
            print(df_display.to_string(index=False))

    # Stage2 过滤: 仅保留在 Stage2 白名单中的 code
    stage2_codes = load_whitelist()
    if stage2_codes is not None and not df.empty and 'code' in df.columns:
        before = len(df)
        df = df[df['code'].isin(stage2_codes)]
        if verbose:
            print(f"[Stage2 Filter] {before} → {len(df)} (过滤 {before - len(df)} 只不在 Stage2 中)")
    elif stage2_codes is None and verbose:
        print("[Stage2 Filter] 白名单不存在，跳过过滤（写全量）")

    # 保存到 CSV (无结果时也要覆盖旧文件)
    df.to_csv(output_file, index=False)
    if verbose:
        print(f"\n结果已保存到: {output_file}")

    return count, df


if __name__ == "__main__":
    run_screener()
