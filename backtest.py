import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.dates as mdates
import matplotlib.colors as mcolors
from matplotlib.ticker import MaxNLocator
from typing import Optional, Tuple


# =====================
# Utility Functions
# =====================
def normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize and format date/time columns without mutating the input DataFrame."""
    out = df.copy()
    out['Datetime'] = pd.to_datetime(out['Date'])
    out = out.sort_values(by='Datetime').reset_index(drop=True)
    out['Date'] = out['Datetime'].dt.strftime("%Y-%m-%d")
    out['time'] = out['Datetime'].dt.strftime('%H:%M:%S')
    return out


def resample(df: pd.DataFrame, sample_duration: int, type_data: str) -> pd.DataFrame:
    """Resample OHLCV data by a given duration and frequency unit without mutating input."""
    out = df.copy()
    time_col = 'Datetime' if 'Datetime' in out.columns else 'Date'
    out['_resample_ts'] = pd.to_datetime(out[time_col])
    out = out.sort_values('_resample_ts').reset_index(drop=True)
    ohlc_dict = {
        'Open': 'first',
        'High': 'max',
        'Low': 'min',
        'Close': 'last',
        'Volume': 'sum',
    }
    result = (
        out.resample(f'{sample_duration}{type_data}', on='_resample_ts', label='left')
        .apply(ohlc_dict)
        .dropna()
        .reset_index()
    )
    return result.rename(columns={'_resample_ts': 'Date'})


# =====================
# Backtest Information
# =====================
class BacktestInformation:
    """
    Hệ thống đánh giá hiệu suất backtest với Equity Curve đồng bộ theo vốn gốc
    và Trade Ledger tách biệt (hỗ trợ DCA, partial close, và đảo chiều trực tiếp).

    Execution contract (next-open, causal):
        Position[t] is the target signal decided at the close of bar t. It is
        executed at the open of bar t+1. During bar t+1 the old position
        (which was Position[t-1]) earns the overnight gap Close[t] -> Open[t+1],
        and the new position (Position[t]) earns Open[t+1] -> Close[t+1].
        Fees for the position change are charged at Open[t+1].

        Indexing in the frame (A = active position):
            A[0] = 0 (no signal can execute before the first bar)
            A[t] = Position[t-1] for t >= 1
            gain[t] = A[t] * (Close[t] - Open[t]) + A[t-1] * (Open[t] - Close[t-1])
            input_pos[t] = A[t] - A[t-1]   (executed delta at Open[t])
            fee_cost[t] = fee * Open[t] * |input_pos[t]|

        Position[t] is the signal/target; `active_position` is the position
        actually held during the bar after the open execution.

    Parameters:
        Datetime: Series thời gian của từng bar.
        Position: Series tín hiệu vị thế mục tiêu tại từng bar (dương = Long, âm = Short, 0 = Flat).
        Close: Series giá đóng cửa tại từng bar.
        Open: Series giá mở cửa tại từng bar. Bắt buộc cho next-open execution.
        round_trip_fee: Phí giao dịch khứ hồi (round-trip fee rate, ví dụ 0.001 = 0.1% cho 2 chiều).
        initial_capital: Vốn gốc ban đầu. Mặc định = max(|Position|) * Close[0].
        periods_per_year: Số ngày chuẩn hóa 1 năm (365 cho crypto, 252 cho chứng khoán).
    """

    def __init__(
        self,
        Datetime: pd.Series,
        Position: pd.Series,
        Close: pd.Series,
        Open: Optional[pd.Series] = None,
        round_trip_fee: Optional[float] = None,
        initial_capital: Optional[float] = None,
        periods_per_year: int = 365,
    ):
        # Backward-compatible legacy positional call: (..., Close, round_trip_fee)
        # is accepted only to fail loudly about the missing Open series.
        if Open is not None and not isinstance(Open, (pd.Series, pd.Index, np.ndarray, list, tuple)):
            if round_trip_fee is None:
                round_trip_fee = Open
                Open = None

        if Open is None:
            raise ValueError(
                "Open prices are required: BacktestInformation uses causal "
                "next-open execution (signal at close t fills at open t+1). "
                "Pass Open=... aligned with Datetime/Position/Close."
            )
        if round_trip_fee is None:
            raise TypeError("round_trip_fee is required.")
        if len(Datetime) == 0:
            raise ValueError("Input series cannot be empty.")

        if len(Open) != len(Datetime):
            raise ValueError("Open must have the same length as Datetime/Position/Close.")

        self.fee = float(round_trip_fee) / 2.0  # One-way fee rate
        self.periods_per_year = int(periods_per_year)

        open_values = Open.astype(float).values if isinstance(Open, pd.Series) else np.asarray(Open, dtype=float)
        df = pd.DataFrame({
            'Datetime': pd.to_datetime(Datetime.values),
            'Position': Position.astype(float).values,
            'Close': Close.astype(float).values,
            'Open': open_values,
        })
        df = df.sort_values('Datetime').reset_index(drop=True)

        max_pos = float(df['Position'].abs().max())
        if initial_capital is not None:
            if initial_capital <= 0:
                raise ValueError("initial_capital must be positive.")
            self.initial_capital = float(initial_capital)
        else:
            base_units = max_pos if max_pos > 0 else 1.0
            self.initial_capital = base_units * float(df['Close'].iloc[0])

        # Active position held from this bar's open through its close.
        # Signal at close t-1 executes at open t, so A[t] = Position[t-1].
        df['active_position'] = df['Position'].shift(1).fillna(0.0)
        df['input_pos'] = df['active_position'].diff().fillna(df['active_position'].iloc[0])
        prev_active = df['active_position'].shift(1).fillna(0.0)
        gap = (df['Open'] - df['Close'].shift(1)).fillna(0.0)
        df['gain'] = (
            df['active_position'] * (df['Close'] - df['Open'])
            + prev_active * gap
        ).fillna(0.0)
        df['fee_cost'] = self.fee * df['Open'] * np.abs(df['input_pos'])
        df['gain_after_fee'] = df['gain'] - df['fee_cost']

        df['total_gain'] = df['gain'].cumsum()
        df['total_gain_after_fee'] = df['gain_after_fee'].cumsum()

        df['equity_before_fee'] = self.initial_capital + df['total_gain']
        df['equity'] = self.initial_capital + df['total_gain_after_fee']

        df['return_pct_before_fee'] = (df['equity_before_fee'] / self.initial_capital - 1.0) * 100.0
        df['return_pct'] = (df['equity'] / self.initial_capital - 1.0) * 100.0

        df = df.set_index('Datetime')
        self.df = df
        self.df2 = df[df['input_pos'] != 0].copy()
        self.trades = self._build_trade_ledger()

    # =====================
    # Trade Ledger Engine
    # =====================
    def _build_trade_ledger(self) -> pd.DataFrame:
        """
        Xây dựng sổ lệnh (Trade Ledger) bằng state machine:
        - Tính giá vốn bình quân gia quyền (VWAP entry) khi nhồi lệnh (DCA).
        - Phân bổ phí vào và tính PnL thực tế theo từng phần khi giảm vị thế (partial close).
        - Tách thành 2 giao dịch độc lập (đóng vị thế cũ + mở vị thế mới) khi đảo chiều (Long <-> Short).
        - Đánh dấu giá thị trường (mark-to-market) nếu còn vị thế mở ở cuối kỳ backtest.
        """
        columns = [
            'side', 'entry_time', 'exit_time', 'entry_price', 'exit_price',
            'qty', 'max_pos_size', 'gross_pnl', 'fee', 'net_pnl',
            'gross_return_pct', 'net_return_pct', 'is_open'
        ]

        trades_list = []
        pos = 0.0
        avg_entry = 0.0
        entry_time = None
        entry_fee_accum = 0.0
        max_pos_size = 0.0

        timestamps = self.df.index
        positions = self.df['active_position'].values
        prices = self.df['Open'].values
        closes = self.df['Close'].values

        for ts, target_pos, price in zip(timestamps, positions, prices):
            if np.isclose(target_pos, pos, rtol=0.0, atol=1e-12):
                continue

            # Case 1: Mở vị thế mới từ trạng thái phẳng (0 -> != 0)
            if np.isclose(pos, 0.0, rtol=0.0, atol=1e-12):
                pos = target_pos
                avg_entry = price
                entry_time = ts
                entry_fee_accum = self.fee * price * abs(target_pos)
                max_pos_size = abs(target_pos)

            # Case 2: Cùng chiều với vị thế hiện tại
            elif np.sign(target_pos) == np.sign(pos):
                if abs(target_pos) > abs(pos):
                    # Nhồi lệnh (Scale-in / DCA) -> cập nhật giá vốn bình quân
                    added_qty = abs(target_pos) - abs(pos)
                    avg_entry = (abs(pos) * avg_entry + added_qty * price) / abs(target_pos)
                    entry_fee_accum += self.fee * price * added_qty
                    pos = target_pos
                    max_pos_size = max(max_pos_size, abs(target_pos))
                else:
                    # Chốt bớt một phần (Partial scale-out)
                    closed_qty = abs(pos) - abs(target_pos)
                    close_ratio = closed_qty / abs(pos)
                    alloc_entry_fee = entry_fee_accum * close_ratio
                    exit_fee = self.fee * price * closed_qty
                    total_fee = alloc_entry_fee + exit_fee

                    gross_pnl = (price - avg_entry) * closed_qty if pos > 0 else (avg_entry - price) * closed_qty
                    net_pnl = gross_pnl - total_fee
                    notional = avg_entry * closed_qty

                    trades_list.append({
                        'side': 'Long' if pos > 0 else 'Short',
                        'entry_time': entry_time,
                        'exit_time': ts,
                        'entry_price': avg_entry,
                        'exit_price': price,
                        'qty': closed_qty,
                        'max_pos_size': max_pos_size,
                        'gross_pnl': gross_pnl,
                        'fee': total_fee,
                        'net_pnl': net_pnl,
                        'gross_return_pct': (gross_pnl / notional) * 100.0 if notional > 0 else 0.0,
                        'net_return_pct': (net_pnl / notional) * 100.0 if notional > 0 else 0.0,
                        'is_open': False,
                    })

                    entry_fee_accum -= alloc_entry_fee
                    pos = target_pos

            # Case 3: Đóng toàn bộ (target_pos == 0) hoặc Đảo chiều trực tiếp (Long <-> Short)
            else:
                closed_qty = abs(pos)
                exit_fee = self.fee * price * closed_qty
                total_fee = entry_fee_accum + exit_fee

                gross_pnl = (price - avg_entry) * closed_qty if pos > 0 else (avg_entry - price) * closed_qty
                net_pnl = gross_pnl - total_fee
                notional = avg_entry * closed_qty

                trades_list.append({
                    'side': 'Long' if pos > 0 else 'Short',
                    'entry_time': entry_time,
                    'exit_time': ts,
                    'entry_price': avg_entry,
                    'exit_price': price,
                    'qty': closed_qty,
                    'max_pos_size': max_pos_size,
                    'gross_pnl': gross_pnl,
                    'fee': total_fee,
                    'net_pnl': net_pnl,
                    'gross_return_pct': (gross_pnl / notional) * 100.0 if notional > 0 else 0.0,
                    'net_return_pct': (net_pnl / notional) * 100.0 if notional > 0 else 0.0,
                    'is_open': False,
                })

                if np.isclose(target_pos, 0.0, rtol=0.0, atol=1e-12):
                    pos = 0.0
                    avg_entry = 0.0
                    entry_time = None
                    entry_fee_accum = 0.0
                    max_pos_size = 0.0
                else:
                    # Mở ngay vị thế ngược chiều tại cùng mức giá
                    pos = target_pos
                    avg_entry = price
                    entry_time = ts
                    entry_fee_accum = self.fee * price * abs(target_pos)
                    max_pos_size = abs(target_pos)

        # Đánh dấu mark-to-market nếu còn vị thế chưa đóng ở bar cuối cùng
        if not np.isclose(pos, 0.0, rtol=0.0, atol=1e-12):
            last_ts = timestamps[-1]
            last_price = closes[-1]
            open_qty = abs(pos)
            gross_pnl = (last_price - avg_entry) * open_qty if pos > 0 else (avg_entry - last_price) * open_qty
            net_pnl = gross_pnl - entry_fee_accum
            notional = avg_entry * open_qty

            trades_list.append({
                'side': 'Long' if pos > 0 else 'Short',
                'entry_time': entry_time,
                'exit_time': last_ts,
                'entry_price': avg_entry,
                'exit_price': last_price,
                'qty': open_qty,
                'max_pos_size': max_pos_size,
                'gross_pnl': gross_pnl,
                'fee': entry_fee_accum,
                'net_pnl': net_pnl,
                'gross_return_pct': (gross_pnl / notional) * 100.0 if notional > 0 else 0.0,
                'net_return_pct': (net_pnl / notional) * 100.0 if notional > 0 else 0.0,
                'is_open': True,
            })

        if not trades_list:
            return pd.DataFrame(columns=columns)
        return pd.DataFrame(trades_list, columns=columns)

    # =====================
    # Equity & Benchmark Helpers
    # =====================
    def _daily_equity(self, after_fee: bool = True) -> pd.Series:
        col = 'equity' if after_fee else 'equity_before_fee'
        return self.df[col].resample("1D").last().dropna()

    def _daily_returns(self, after_fee: bool = True) -> pd.Series:
        eq_daily = self._daily_equity(after_fee=after_fee)
        if eq_daily.empty:
            return pd.Series(dtype=float)
        ret = eq_daily.pct_change()
        ret.iloc[0] = (eq_daily.iloc[0] - self.initial_capital) / self.initial_capital
        return ret.replace([np.inf, -np.inf], np.nan).dropna()

    def _calculate_buy_hold(self) -> Tuple[pd.Series, float]:
        """Tính đường cong lợi suất (%) và Sharpe Ratio cho Buy & Hold trên cùng vốn gốc."""
        initial_price = float(self.df['Close'].iloc[0])
        bh_equity = self.initial_capital * (self.df['Close'] / initial_price)
        bh_equity_daily = bh_equity.resample("1D").last().dropna()
        bh_return_perc = (bh_equity_daily / self.initial_capital - 1.0) * 100.0

        bh_daily_ret = bh_equity_daily.pct_change()
        bh_daily_ret.iloc[0] = (bh_equity_daily.iloc[0] - self.initial_capital) / self.initial_capital
        bh_daily_ret = bh_daily_ret.replace([np.inf, -np.inf], np.nan).dropna()

        buy_hold_sharpe = 0.0
        if len(bh_daily_ret) > 1 and bh_daily_ret.std() > 0:
            buy_hold_sharpe = float((bh_daily_ret.mean() / bh_daily_ret.std()) * np.sqrt(self.periods_per_year))

        return bh_return_perc, buy_hold_sharpe

    # =====================
    # Dashboard & Heatmap Visualization
    # =====================
    def plot_dashboard(self, figsize: Tuple[int, int] = (15, 8), show_buy_hold: bool = True) -> None:
        """
        Vẽ dashboard gồm:
        1. Return % curve (after fee, before fee, Buy & Hold, High-water mark) trên cùng vốn gốc.
        2. Drawdown % curve đồng bộ với MDD và Ulcer Index.
        3. Position size (tự động chuyển sang intraday nếu chiến thuật đóng hết vị thế cuối ngày).
        """
        eq_daily = self._daily_equity(after_fee=True)
        eq_prefee_daily = self._daily_equity(after_fee=False)

        actual_start_date = self.df.index.min().normalize()
        eq_daily = eq_daily[eq_daily.index >= actual_start_date]
        eq_prefee_daily = eq_prefee_daily[eq_prefee_daily.index >= actual_start_date]

        return_perc = (eq_daily / self.initial_capital - 1.0) * 100.0
        prefee_perc = (eq_prefee_daily / self.initial_capital - 1.0) * 100.0
        return_perc_peak = return_perc.cummax().clip(lower=0.0)

        eq_peak = eq_daily.cummax().clip(lower=self.initial_capital)
        drawdown_perc = ((eq_daily - eq_peak) / eq_peak) * 100.0

        if show_buy_hold:
            buy_hold_perc, buy_hold_sharpe = self._calculate_buy_hold()
            buy_hold_perc = buy_hold_perc[buy_hold_perc.index >= actual_start_date]

        fig, axs = plt.subplots(3, 1, figsize=figsize, gridspec_kw={"height_ratios": [3, 1, 1]}, sharex=True)

        sharpe_after = self.Sharpe_after_fee()
        sharpe_before = self.Sharpe()

        # 1. Return % curve
        axs[0].plot(
            return_perc.index, return_perc,
            label=f"Return % after fee (Sharpe: {sharpe_after:.2f})",
            color="orange", linewidth=1.5
        )
        axs[0].plot(
            prefee_perc.index, prefee_perc,
            label=f"Return % before fee (Sharpe: {sharpe_before:.2f})",
            color="tab:blue", linewidth=1.2
        )
        if show_buy_hold:
            axs[0].plot(
                buy_hold_perc.index, buy_hold_perc,
                label=f"Buy & Hold (Sharpe: {buy_hold_sharpe:.2f})",
                color="gray", linewidth=1.2, linestyle="--"
            )
        axs[0].plot(
            return_perc.index, return_perc_peak,
            color='gray', linewidth=0.8, alpha=0.7, label="High-water mark"
        )
        axs[0].set_ylabel("Return (%)")
        axs[0].legend()
        axs[0].grid(True, alpha=0.3)

        # 2. Drawdown %
        axs[1].fill_between(drawdown_perc.index, drawdown_perc, 0, color='red', alpha=0.4, label='Drawdown %')
        axs[1].plot(drawdown_perc.index, drawdown_perc, color='darkred', linewidth=1)
        axs[1].set_ylabel("Drawdown (%)")
        axs[1].legend()
        axs[1].grid(True, alpha=0.3)

        # 3. Position size
        position_daily = self.df['Position'].resample("1D").last().dropna()
        position_daily = position_daily[position_daily.index >= actual_start_date]
        if (position_daily == 0).all() and (self.df['Position'] != 0).any():
            pos_series = self.df['Position']
        else:
            pos_series = position_daily

        max_p = max(1, int(np.ceil(self.df['Position'].abs().max())))
        axs[2].fill_between(
            pos_series.index, 0, pos_series,
            where=(pos_series > 0), color='#2ca02c', alpha=0.6, label='Long', step='post'
        )
        axs[2].fill_between(
            pos_series.index, 0, pos_series,
            where=(pos_series < 0), color='#d62728', alpha=0.6, label='Short', step='post'
        )
        axs[2].axhline(0, color='black', linewidth=0.8, alpha=0.5)
        axs[2].set_ylabel("Position size")
        axs[2].set_xlabel("Date")
        axs[2].set_ylim(-max_p - 0.5, max_p + 0.5)
        axs[2].yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        axs[2].legend(title="Position")
        axs[2].grid(True, alpha=0.3)

        if return_perc.index.min() < return_perc.index.max():
            for ax in axs:
                ax.set_xlim(return_perc.index.min(), return_perc.index.max())

        axs[-1].xaxis.set_major_locator(mdates.AutoDateLocator())
        axs[-1].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))

        fig.tight_layout()
        plt.show()

    def plot_monthly_returns_heatmap(self, figsize: Tuple[int, int] = (12, 6)) -> None:
        """Vẽ heatmap lợi suất kép hàng tháng (%) trên vốn gốc."""
        eq_monthly = self.df['equity'].resample("ME").last().dropna()
        monthly_returns = eq_monthly.pct_change()
        if not eq_monthly.empty:
            monthly_returns.iloc[0] = (eq_monthly.iloc[0] - self.initial_capital) / self.initial_capital
        monthly_returns = monthly_returns.dropna() * 100.0

        years = sorted(set(monthly_returns.index.year))
        months = range(1, 13)
        heatmap_data = pd.DataFrame(0.0, index=years, columns=months, dtype=float)

        for idx, value in monthly_returns.items():
            heatmap_data.loc[idx.year, idx.month] = float(value)

        fig, ax = plt.subplots(figsize=figsize)
        colors = ['#d62728', '#ffffff', '#2ca02c']
        custom_cmap = mcolors.LinearSegmentedColormap.from_list('red_white_green', colors, N=256)

        sns.heatmap(
            heatmap_data, annot=True, fmt=".2f", cmap=custom_cmap,
            center=0, ax=ax, cbar_kws={'label': 'Monthly Return (%)'}
        )
        ax.set_title('Monthly Returns Heatmap (%)', fontsize=14, fontweight='bold')
        ax.set_xlabel('Month')
        ax.set_ylabel('Year')
        ax.set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                            'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])

        plt.tight_layout()
        plt.show()

    # =====================
    # Combined Analysis & Summary Report
    # =====================
    def analyze(self, figsize: Tuple[int, int] = (15, 8), show_buy_hold: bool = True) -> None:
        """Hiển thị toàn bộ báo cáo chỉ số, dashboard và heatmap tháng."""
        self.metrics(plot=True)
        print("\n" + "=" * 50 + "\n")
        self.plot_dashboard(figsize=figsize, show_buy_hold=show_buy_hold)
        print("\n" + "=" * 30 + " Monthly Returns Analysis " + "=" * 30 + "\n")
        self.plot_monthly_returns_heatmap()

    def metrics(self, plot: bool = True) -> None:
        """In báo cáo tổng hợp các chỉ số hiệu suất."""
        if not plot:
            return

        print('Initial Capital:', np.round(self.initial_capital, 2))
        print('Turnover Margin (bps):', np.round(self.Margin(), 2))
        print('Turnover Margin after fee (bps):', np.round(self.Margin_after_fee(), 2))
        mdd_abs, mdd_pct = self.MDD()
        print(f"MDD: {np.round(mdd_abs, 2)} ({np.round(mdd_pct, 2)}%)")
        print("CAGR:", f"{np.round(self.Return() * 100, 2)}%")
        print("Calmar (CAGR/MDD):", np.round(self.CAGR_MDD_Ratio(), 2))
        print("Sharpe after fee:", np.round(self.Sharpe_after_fee(), 2))

        avg_profit_win, avg_loss_loss = self.AvgWinLoss()
        long_hr, long_cnt = self.Hitrate_long()
        short_hr, short_cnt = self.Hitrate_short()

        data = [
            ('Total trades', self.Number_of_trade()),
            ('Profit per trade', np.round(self.Profit_per_trade(), 2)),
            ('Total Profit', f"{np.round(self.df['total_gain'].iloc[-1], 2)} ({np.round(self.Total_Return_Percent(), 2)}%)"),
            ('Profit after fee', f"{np.round(self.Profit_after_fee(), 2)} ({np.round(self.Total_Return_Percent_After_Fee(), 2)}%)"),
            ('Trades per day', np.round(self.Trading_per_day(), 2)),
            ('Profit per year', np.round(self.Profit_per_year(), 2)),
            ('HitRate', f"{np.round(self.Hitrate() * 100, 2)}%"),
            ('Daily HitRate', f"{np.round(self.Hitrate_per_day() * 100, 2)}%"),
            ('Average profit when winning', f"{np.round(avg_profit_win, 2)}%"),
            ('Average loss when losing', f"{np.round(avg_loss_loss, 2)}%"),
            ('Long', long_cnt),
            ('Short', short_cnt),
            ('Hitrate long', f"{np.round(long_hr * 100, 2)}%"),
            ('Hitrate short', f"{np.round(short_hr * 100, 2)}%"),
            ('Longest consecutive losing days', self.Longest_consecutive_losing_days()),
            ('Ulcer Index', self.Ulcer_Index()),
            ('CDaR (95%)', self.CDaR()),
            ('Kelly Criterion', self.Kelly_Criterion()),
        ]
        for row in data:
            print('{:>32}: {:>1}'.format(*row))

    # =====================
    # Risk & Drawdown Metrics (Equity-based)
    # =====================
    def MDD(self) -> Tuple[float, float]:
        """Maximum Drawdown tuyệt đối và phần trăm trên đường Equity sau phí (daily)."""
        eq = self._daily_equity(after_fee=True)
        if eq.empty:
            return 0.0, 0.0
        peak = eq.cummax().clip(lower=self.initial_capital)
        dd_abs = peak - eq
        dd_pct = np.where(peak > 0, (dd_abs / peak) * 100.0, 0.0)
        return float(dd_abs.max()), float(np.max(dd_pct))

    def Ulcer_Index(self) -> float:
        """Tính Ulcer Index trên daily equity curve."""
        eq_daily = self._daily_equity(after_fee=True)
        if eq_daily.empty:
            return 0.0
        peak = eq_daily.cummax().clip(lower=self.initial_capital)
        dd_pct = np.where(peak > 0, ((peak - eq_daily) / peak) * 100.0, 0.0)
        ui = np.sqrt(np.mean(dd_pct ** 2))
        return float(np.round(ui, 2))

    def CDaR(self, alpha: float = 0.95) -> float:
        """Tính Conditional Drawdown at Risk (CDaR %) trên daily equity curve."""
        eq_daily = self._daily_equity(after_fee=True)
        if eq_daily.empty:
            return 0.0
        peak = eq_daily.cummax().clip(lower=self.initial_capital)
        dd_pct = pd.Series(
            np.where(peak > 0, ((peak - eq_daily) / peak) * 100.0, 0.0),
            index=eq_daily.index
        )
        sorted_dd = dd_pct.sort_values(ascending=False)
        tail_count = max(1, int(np.ceil(round(len(sorted_dd) * (1.0 - alpha), 12))))
        cdd = sorted_dd.iloc[:tail_count].mean()
        return float(np.round(cdd, 2))

    def Return(self) -> float:
        """Tính Compound Annual Growth Rate (CAGR) dạng số thập phân trên equity sau phí."""
        total_days = (self.df.index[-1] - self.df.index[0]).total_seconds() / 86400.0
        final_eq = float(self.df['equity'].iloc[-1])
        if total_days <= 0:
            return 0.0
        if final_eq <= 0:
            return -1.0
        years = total_days / 365.25
        return float((final_eq / self.initial_capital) ** (1.0 / years) - 1.0)

    def CAGR_MDD_Ratio(self) -> float:
        """Tính Calmar Ratio = CAGR / MDD."""
        cagr = self.Return()
        mdd_pct = self.MDD()[1] / 100.0
        if mdd_pct <= 0:
            return float('inf') if cagr > 0 else 0.0
        return float(cagr / mdd_pct)

    def Total_Return_Percent(self) -> float:
        """Tổng lợi suất % trước phí trên vốn gốc."""
        return float((self.df['equity_before_fee'].iloc[-1] / self.initial_capital - 1.0) * 100.0)

    def Total_Return_Percent_After_Fee(self) -> float:
        """Tổng lợi suất % sau phí trên vốn gốc."""
        return float((self.df['equity'].iloc[-1] / self.initial_capital - 1.0) * 100.0)

    def Sharpe(self) -> float:
        """Sharpe Ratio trước phí từ chuỗi lợi suất hàng ngày."""
        ret = self._daily_returns(after_fee=False)
        if len(ret) < 2 or ret.std() == 0:
            return 0.0
        return float((ret.mean() / ret.std()) * np.sqrt(self.periods_per_year))

    def Sharpe_after_fee(self) -> float:
        """Sharpe Ratio sau phí từ chuỗi lợi suất hàng ngày."""
        ret = self._daily_returns(after_fee=True)
        if len(ret) < 2 or ret.std() == 0:
            return 0.0
        return float((ret.mean() / ret.std()) * np.sqrt(self.periods_per_year))

    def Longest_consecutive_losing_days(self) -> int:
        """Số ngày giao dịch thua lỗ liên tiếp dài nhất (bỏ qua ngày không phát sinh PnL)."""
        eq_daily = self._daily_equity(after_fee=True)
        if eq_daily.empty:
            return 0
        daily_pnl = eq_daily.diff()
        daily_pnl.iloc[0] = eq_daily.iloc[0] - self.initial_capital

        active_pnl = daily_pnl[daily_pnl != 0]
        if active_pnl.empty:
            return 0
        is_loss = active_pnl < 0
        streaks = is_loss.astype(int).groupby((~is_loss).cumsum()).sum()
        return int(streaks.max())

    # =====================
    # Trade-level Metrics (Trade Ledger-based)
    # =====================
    def Number_of_trade(self) -> int:
        """Tổng số giao dịch từ Trade Ledger."""
        return int(len(self.trades))

    def Hitrate(self) -> float:
        """Tỷ lệ lệnh thắng sau phí."""
        if self.trades.empty:
            return 0.0
        return float((self.trades['net_pnl'] > 0).mean())

    def Hitrate_long(self) -> Tuple[float, int]:
        """Tỷ lệ thắng và tổng số lệnh Long."""
        if self.trades.empty:
            return 0.0, 0
        long_trades = self.trades[self.trades['side'] == 'Long']
        cnt = len(long_trades)
        if cnt == 0:
            return 0.0, 0
        return float((long_trades['net_pnl'] > 0).mean()), int(cnt)

    def Hitrate_short(self) -> Tuple[float, int]:
        """Tỷ lệ thắng và tổng số lệnh Short."""
        if self.trades.empty:
            return 0.0, 0
        short_trades = self.trades[self.trades['side'] == 'Short']
        cnt = len(short_trades)
        if cnt == 0:
            return 0.0, 0
        return float((short_trades['net_pnl'] > 0).mean()), int(cnt)

    def AvgWinLoss(self) -> Tuple[float, float]:
        """Lợi nhuận trung bình (%) lệnh thắng và lỗ trung bình (%) lệnh thua (sau phí)."""
        if self.trades.empty:
            return 0.0, 0.0
        wins = self.trades[self.trades['net_pnl'] > 0]['net_return_pct']
        losses = self.trades[self.trades['net_pnl'] < 0]['net_return_pct']
        avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
        avg_loss = float(losses.mean()) if len(losses) > 0 else 0.0
        return avg_win, avg_loss

    def Kelly_Criterion(self, fractional: float = 1.0) -> float:
        """Tính tỷ lệ Kelly đồng nhất trên Trade Ledger sau phí."""
        if self.trades.empty:
            return 0.0
        p = self.Hitrate()
        avg_win_pct, avg_loss_pct = self.AvgWinLoss()
        W = abs(avg_win_pct) / 100.0
        L = abs(avg_loss_pct) / 100.0

        if p <= 0.0 or W == 0.0:
            return 0.0
        if L == 0.0:
            return float(np.round(min(fractional, 1.0), 4))
        if p >= 1.0:
            return 0.0

        b = W / L
        q = 1.0 - p
        f_star = max(p - (q / b), 0.0)
        return float(np.round(f_star * fractional, 4))

    def Profit_per_trade(self) -> float:
        """Lợi nhuận ròng trung bình trên mỗi lệnh."""
        n = self.Number_of_trade()
        if n == 0:
            return 0.0
        return float(self.Profit_after_fee() / n)

    # =====================
    # Activity & Turnover Metrics
    # =====================
    def Profit_after_fee(self) -> float:
        return float(self.df['total_gain_after_fee'].iloc[-1])

    def Profit_per_day(self) -> float:
        n_days = len(self._daily_equity(after_fee=True))
        return float(self.Profit_after_fee() / n_days) if n_days > 0 else 0.0

    def Profit_per_year(self) -> float:
        total_days = (self.df.index[-1] - self.df.index[0]).total_seconds() / 86400.0
        if total_days <= 0:
            return self.Profit_after_fee()
        return float(self.Profit_after_fee() * (365.25 / total_days))

    def Trading_per_day(self) -> float:
        n_days = len(self._daily_equity(after_fee=True))
        return float(self.Number_of_trade() / n_days) if n_days > 0 else 0.0

    def Count_day_trade(self) -> float:
        daily_abs_pos = self.df['Position'].abs().resample("1D").sum().dropna()
        if daily_abs_pos.empty:
            return 0.0
        return float(np.round((daily_abs_pos != 0).mean() * 100.0, 2))

    def Overnight_holding(self) -> float:
        eod_pos = self.df['Position'].resample("1D").last().dropna()
        if eod_pos.empty:
            return 0.0
        return float(np.round((eod_pos != 0).mean() * 100.0, 2))

    def Margin(self) -> float:
        """PnL trước phí trên tổng giá trị giao dịch tại giá mở cửa thực thi (bps)."""
        turnover = float((self.df['Open'] * np.abs(self.df['input_pos'])).sum())
        if turnover == 0:
            return 0.0
        return float((self.df['total_gain'].iloc[-1] / turnover) * 10000.0)

    def Margin_after_fee(self) -> float:
        """PnL sau phí trên tổng giá trị giao dịch tại giá mở cửa thực thi (bps)."""
        turnover = float((self.df['Open'] * np.abs(self.df['input_pos'])).sum())
        if turnover == 0:
            return 0.0
        return float((self.df['total_gain_after_fee'].iloc[-1] / turnover) * 10000.0)

    def Hitrate_per_day(self) -> float:
        gain_daily = self.df['gain_after_fee'].resample("1D").sum().dropna()
        active = gain_daily[gain_daily != 0]
        return float((active > 0).mean()) if len(active) > 0 else 0.0

    def Hitrate_per_week(self) -> float:
        gain_weekly = self.df['gain_after_fee'].resample("1W").sum().dropna()
        active = gain_weekly[gain_weekly != 0]
        return float((active > 0).mean()) if len(active) > 0 else 0.0

    def Hitrate_per_month(self) -> float:
        gain_monthly = self.df['gain_after_fee'].resample("ME").sum().dropna()
        active = gain_monthly[gain_monthly != 0]
        return float((active > 0).mean()) if len(active) > 0 else 0.0