from sklearn.metrics import f1_score, jaccard_score


def debris_metrics(y_true, y_pred, debris_id):
    return {
        "debris_iou": float(jaccard_score(y_true, y_pred, labels=[debris_id], average=None, zero_division=0)[0]),
        "debris_f1": float(f1_score(y_true, y_pred, labels=[debris_id], average=None, zero_division=0)[0]),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }
