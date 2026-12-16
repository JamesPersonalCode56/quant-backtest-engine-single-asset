try:
    from .backtest import BacktestInformation as VectorizeBT
except ImportError:
    from backtest import BacktestInformation as VectorizeBT
