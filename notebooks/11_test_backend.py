"""
notebooks/11_test_backend.py (updated for the regional-aware predict.py)

Tests both National and Regional predictions across all 5 live models,
plus confirms ARIMA correctly refuses to run for either.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.predict import recommend_model, check_guardrail, predict_historical, predict_future
from src import load_data

NATIONAL = load_data.TARGET_COL                      # "National Hourly Demand"
TEST_REGION = "Northen Region Hourly Demand"          # pick one region to spot-check


def run_test(label, fn):
    print(f"\n{'='*60}\n{label}\n{'='*60}")
    t0 = time.time()
    try:
        result = fn()
        print(result)
    except Exception as e:
        print(f"FAILED: {type(e).__name__}: {e}")
    print(f"Time: {time.time()-t0:.1f}s")


# ---------------------------------------------------------------------------
print("=" * 60)
print("TEST 1: Model recommendation + guardrail logic")
print("=" * 60)
for horizon in [6, 48, 72]:
    rec = recommend_model(horizon)
    print(f"  {horizon}hr -> recommended: {rec['recommended']} ({rec['category']})")

guardrail = check_guardrail("XGBoost", 168)
print(f"\nGuardrail check (XGBoost, 168hr): ok={guardrail['ok']}")
if guardrail["message"]:
    print(f"  Message: {guardrail['message']}")

# ---------------------------------------------------------------------------
run_test(
    "TEST 2: Historical - XGBoost, NATIONAL, known week",
    lambda: (lambda r: (r["df"].head(), r["metrics"]))(
        predict_historical("XGBoost", "2024-01-01", "2024-01-07", region=NATIONAL)
    ),
)

run_test(
    f"TEST 3: Historical - XGBoost, REGIONAL ({TEST_REGION}), known week",
    lambda: (lambda r: (r["df"].head(), r["metrics"]))(
        predict_historical("XGBoost", "2024-01-01", "2024-01-07", region=TEST_REGION)
    ),
)

run_test(
    "TEST 4: Future - XGBoost, NATIONAL, 24hr",
    lambda: (lambda r: (r["df"], r["disclaimer"]))(
        predict_future("XGBoost", 24, region=NATIONAL)
    ),
)

run_test(
    f"TEST 5: Future - XGBoost, REGIONAL ({TEST_REGION}), 24hr",
    lambda: (lambda r: (r["df"], r["disclaimer"]))(
        predict_future("XGBoost", 24, region=TEST_REGION)
    ),
)

# ---------------------------------------------------------------------------
run_test(
    "TEST 6: Historical - SARIMA, NATIONAL, 2 weeks (daily)",
    lambda: (lambda r: (r["df"], r["metrics"]))(
        predict_historical("SARIMA", "2024-01-01", "2024-01-14", region=NATIONAL)
    ),
)

run_test(
    f"TEST 7: Historical - SARIMA, REGIONAL ({TEST_REGION}), 2 weeks (daily)",
    lambda: (lambda r: (r["df"], r["metrics"]))(
        predict_historical("SARIMA", "2024-01-01", "2024-01-14", region=TEST_REGION)
    ),
)

run_test(
    f"TEST 8: Future - SARIMA, REGIONAL ({TEST_REGION}), 5 days",
    lambda: (lambda r: (r["df"], r["disclaimer"]))(
        predict_future("SARIMA", 120, region=TEST_REGION)  # 120hr -> 5 days
    ),
)

# ---------------------------------------------------------------------------
run_test(
    f"TEST 9: Historical - Prophet, REGIONAL ({TEST_REGION}), known week",
    lambda: (lambda r: (r["df"], r["metrics"]))(
        predict_historical("Prophet", "2024-01-01", "2024-01-07", region=TEST_REGION)
    ),
)

run_test(
    f"TEST 10: Future - Prophet, REGIONAL ({TEST_REGION}), 3 days",
    lambda: (lambda r: (r["df"], r["disclaimer"]))(
        predict_future("Prophet", 72, region=TEST_REGION)
    ),
)

# ---------------------------------------------------------------------------
run_test(
    f"TEST 11: Historical - LSTM, REGIONAL ({TEST_REGION}), 1 day (slow, hour-by-hour)",
    lambda: (lambda r: (r["df"], r["metrics"]))(
        predict_historical("LSTM", "2024-01-01", "2024-01-02", region=TEST_REGION)
    ),
)

run_test(
    f"TEST 12: Future - LSTM, REGIONAL ({TEST_REGION}), 24hr",
    lambda: (lambda r: (r["df"], r["disclaimer"]))(
        predict_future("LSTM", 24, region=TEST_REGION)
    ),
)

# ---------------------------------------------------------------------------
run_test(
    f"TEST 13: Future - GRU, REGIONAL ({TEST_REGION}), 24hr",
    lambda: (lambda r: (r["df"], r["disclaimer"]))(
        predict_future("GRU", 24, region=TEST_REGION)
    ),
)

# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("TEST 14: ARIMA should refuse to run, National AND Regional")
print("=" * 60)
for region_to_try in [NATIONAL, TEST_REGION]:
    try:
        predict_historical("ARIMA", "2024-01-01", "2024-01-07", region=region_to_try)
        print(f"UNEXPECTED: ARIMA ran for region={region_to_try}, should have raised NotImplementedError")
    except NotImplementedError as e:
        print(f"Correctly refused for region={region_to_try}: {e}")
    except Exception as e:
        print(f"FAILED with wrong exception type for region={region_to_try}: {type(e).__name__}: {e}")

print("\n" + "=" * 60)
print("ALL TESTS COMPLETE")
print("=" * 60)