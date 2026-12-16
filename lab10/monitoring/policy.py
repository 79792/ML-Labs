"""Retraining trigger policy.

Retrain when EITHER
  1. a drift alert was raised on 3 consecutive days, OR
  2. accuracy on freshly labelled data drops by more than 5 percentage points
     below the deployed model's accuracy (0.917 -> below 0.867).
"""
CONSECUTIVE_DAYS = 3
MAX_ACC_DROP = 0.05


def should_retrain(daily_alerts, current_acc=None, baseline_acc=0.917):
    """daily_alerts: list of bools, one per day, oldest first."""
    run = 0
    for a in daily_alerts:
        run = run + 1 if a else 0
        if run >= CONSECUTIVE_DAYS:
            return True, f"drift alert on {CONSECUTIVE_DAYS} consecutive days"
    if current_acc is not None and baseline_acc - current_acc > MAX_ACC_DROP:
        return True, (f"accuracy dropped {100 * (baseline_acc - current_acc):.1f} points "
                      f"({baseline_acc:.3f} -> {current_acc:.3f})")
    return False, "no trigger"
