"""quant-timing: a backtest platform for strategies that shift allocation
between equity indices and cash.

Layers:
  config      central configuration (periods, costs, rebalancing, grids)
  data        market data sources (online fetch, offline synthesis) and quality checks
  signals     signal construction and thresholding
  strategies  named target-weight builders, registered by name
  engine      single-market simulator and performance metrics
  portfolio   combined multi-market simulator with injectable control rules
  experiments named studies that compose the above and write a run directory
  runstore    run directories with a manifest recording how each run was produced
"""
__version__ = "0.2.0"
