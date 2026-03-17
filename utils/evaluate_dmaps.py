import numpy as np

"""
Script to compare the estimated Depth Maps (MDE) with the ground truth Depth Maps (ZED) and evaluate their accuracy
based on metrics.
"""

def compute_dmap_metrics(dmap_gt: np.ndarray, dmap_est: np.ndarray,) -> dict[str, float]:
    """
    Measures certain metrics to evaluate the quality of the estimated Depth Map (MDE) by comparing to the ground truth Depth Maps (ZED)
    :param dmap_est: estimated Depth Map (MDE)
    :param dmap_gt: measured Depth Map (ZED)
    :return: dict with metrics
    """
    # Initialisieren
    metrics = {}
    y_true = dmap_gt
    y_pred = dmap_est

    # Tiefenwerte dürfen nicht 0, -inf, inf oder NaN sein
    mask = (
            (y_true > 0) &
            (y_pred > 0) &
            np.isfinite(y_true) &
            np.isfinite(y_pred)
    )
    y_true = y_true[mask].astype(np.float32)
    y_pred = y_pred[mask].astype(np.float32)

    # Optional: safety check
    if y_true.size == 0:
        raise ValueError("No valid depth values found after masking.")

    # Relative Metrics
    metrics['AbsRel'] = float(np.mean(np.abs(y_true - y_pred) / y_true))                    # Absolute Relative Difference (AbsRel/ARD)
    metrics['SqRel'] = float(np.mean(((y_true - y_pred) ** 2) / y_true))                    # Squared Relative Difference (SqRel/SRD)
    metrics['RMSE'] = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))                       # Root Mean Squared Error (RMSE)
    metrics['RMSE_log'] = float(np.sqrt(np.mean((np.log(y_true) - np.log(y_pred)) ** 2)))   # RMSE (log)

    # Threshold Accuracy (δ<1.25, δ<1.25², δ<1.25³)
    ratio = np.maximum(y_true / y_pred, y_pred / y_true)
    metrics['delta1'] = float(np.mean(ratio < 1.25))           # 1.25     -> Includes points with up to +- 25% deviation
    metrics['delta2'] = float(np.mean(ratio < 1.25 ** 2))      # 1.5625   -> Includes points with up to +- ~56% deviation
    metrics['delta3'] = float(np.mean(ratio < 1.25 ** 3))      # 1.953125 -> Includes points with up to +- ~95% deviation

    return metrics
