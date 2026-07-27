import sys
import time
from pathlib import Path

# Make src/ importable from outside the package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.predict import recommend_model, predict_historical, predict_future
from src.evaluate import compute_metrics

print("=" * 60)
print("TEST 1: Model recommendation logic")
print("=" * 60)
for horizon in [6, 24, 48, 72, 168]:
    print(f"  {horizon}hr ahead -> recommended: {recommend_model(horizon)}")

print("\n" + "=" * 60)
print("TEST 2: Historical backtest (XGBoost, known date range)")
print("=" * 60)
t0 = time.time()
try:
    hist_result = predict_historical("xgboost", "2024-01-01", "2024-01-07")
    print(hist_result.head(10))
    metrics = compute_metrics(hist_result["actual"], hist_result["predicted"])
    print(f"\nMetrics on this week: {metrics}")
    print(f"(Sanity check: should be roughly in line with Phase 7's 1.02% MAPE)")
except Exception as e:
    print(f"FAILED: {e}")
print(f"Time: {time.time()-t0:.1f}s")

print("\n" + "=" * 60)
print("TEST 3: Future forecast - XGBoost, 24 hours")
print("=" * 60)
t0 = time.time()
try:
    future_result = predict_future("xgboost", periods=24)
    print(future_result)
    print(f"\nFirst predicted timestamp: {future_result['datetime'].min()}")
    print(f"Last predicted timestamp: {future_result['datetime'].max()}")
    print("(Should start right after your dataset's last known hour, ~2024-04-30 23:00)")
except Exception as e:
    print(f"FAILED: {e}")
print(f"Time: {time.time()-t0:.1f}s")

print("\n" + "=" * 60)
print("TEST 4: Future forecast - SARIMA, 5 days")
print("=" * 60)
t0 = time.time()
try:
    sarima_result = predict_future("sarima", periods=5)
    print(sarima_result)
except Exception as e:
    print(f"FAILED: {e}")
print(f"Time: {time.time()-t0:.1f}s")

print("\n" + "=" * 60)
print("TEST 5: Future forecast - Prophet, 24 hours")
print("=" * 60)
t0 = time.time()
try:
    prophet_result = predict_future("prophet", periods=24)
    print(prophet_result.head())
except Exception as e:
    print(f"FAILED: {e}")
print(f"Time: {time.time()-t0:.1f}s")

print("\n" + "=" * 60)
print("TEST 6: Future forecast - LSTM, 24 hours")
print("=" * 60)
t0 = time.time()
try:
    lstm_result = predict_future("lstm", periods=24)
    print(lstm_result)
except Exception as e:
    print(f"FAILED: {e}")
print(f"Time: {time.time()-t0:.1f}s")

print("\n" + "=" * 60)
print("TEST 7: Future forecast - GRU, 24 hours")
print("=" * 60)
t0 = time.time()
try:
    gru_result = predict_future("gru", periods=24)
    print(gru_result)
except Exception as e:
    print(f"FAILED: {e}")
print(f"Time: {time.time()-t0:.1f}s")

print("\n" + "=" * 60)
print("TEST 8: Historical backtest - Prophet, known week")
print("=" * 60)
t0 = time.time()
try:
    prophet_hist = predict_historical("prophet", "2024-01-01", "2024-01-07")
    print(prophet_hist.head(10))
    metrics = compute_metrics(prophet_hist["actual"], prophet_hist["predicted"])
    print(f"\nMetrics on this week: {metrics}")
except Exception as e:
    print(f"FAILED: {e}")
print(f"Time: {time.time()-t0:.1f}s")

print("\n" + "=" * 60)
print("TEST 9: Historical backtest - SARIMA, known range (daily)")
print("=" * 60)
t0 = time.time()
try:
    sarima_hist = predict_historical("sarima", "2024-01-01", "2024-01-14")
    print(sarima_hist)
    metrics = compute_metrics(sarima_hist["actual"], sarima_hist["predicted"])
    print(f"\nMetrics on this period: {metrics}")
    print("(Note: this is DAILY granularity, not hourly)")
except Exception as e:
    print(f"FAILED: {e}")
print(f"Time: {time.time()-t0:.1f}s")

print("\n" + "=" * 60)
print("TEST 10: Historical backtest - LSTM, short range (slow, hour-by-hour)")
print("=" * 60)
t0 = time.time()
try:
    lstm_hist = predict_historical("lstm", "2024-01-01", "2024-01-02")
    print(lstm_hist)
    metrics = compute_metrics(lstm_hist["actual"], lstm_hist["predicted"])
    print(f"\nMetrics on this period: {metrics}")
except Exception as e:
    print(f"FAILED: {e}")
print(f"Time: {time.time()-t0:.1f}s")

print("\n" + "=" * 60)
print("TEST 11: Historical backtest - GRU, short range (slow, hour-by-hour)")
print("=" * 60)
t0 = time.time()
try:
    gru_hist = predict_historical("gru", "2024-01-01", "2024-01-02")
    print(gru_hist)
    metrics = compute_metrics(gru_hist["actual"], gru_hist["predicted"])
    print(f"\nMetrics on this period: {metrics}")
except Exception as e:
    print(f"FAILED: {e}")
print(f"Time: {time.time()-t0:.1f}s")

print("\n" + "=" * 60)
print("TEST 12: ARIMA historical backtest should raise a clear error")
print("=" * 60)
try:
    predict_historical("arima", "2024-01-01", "2024-01-07")
    print("UNEXPECTED: this should have raised NotImplementedError")
except NotImplementedError as e:
    print(f"Correctly raised NotImplementedError: {e}")
except Exception as e:
    print(f"FAILED with wrong exception type: {e}")

print("\n" + "=" * 60)
print("ALL TESTS COMPLETE")
print("=" * 60)