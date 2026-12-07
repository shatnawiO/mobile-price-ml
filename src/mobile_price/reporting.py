import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix


def plot_model_comparison(results, path):
    plt.figure(figsize=(8, 4))
    plt.barh(results["model"], results["val_accuracy"])
    plt.xlabel("Validation accuracy")
    plt.title("Model comparison")
    plt.xlim(0.0, 1.0)
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_confusion(y_true, y_pred, title, path):
    cm = confusion_matrix(y_true, y_pred)
    ConfusionMatrixDisplay(cm).plot(cmap="Blues")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def feature_scores(model, columns):
    if hasattr(model, "feature_importances_"):
        return np.asarray(model.feature_importances_)
    if hasattr(model, "named_steps"):
        last = list(model.named_steps.values())[-1]
        if hasattr(last, "coef_"):
            return np.abs(last.coef_).mean(axis=0)
    return None


def plot_feature_importance(model, columns, path, top=10):
    scores = feature_scores(model, columns)
    if scores is None:
        return False
    order = np.argsort(scores)[::-1][:top]
    names = np.asarray(columns)[order][::-1]
    plt.figure(figsize=(8, 4))
    plt.barh(names, scores[order][::-1])
    plt.title(f"Top {top} important features")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return True
