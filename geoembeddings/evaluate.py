from pathlib import Path
from sklearn.metrics import classification_report


def save_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def save_params(params, path, title="Best hyperparameters"):
    lines = [title, "=" * len(title), ""]
    lines += [f"{k}: {v}" for k, v in params.items()]
    save_text(path, "\n".join(lines) + "\n")


def evaluate_and_save(model, X_test, y_test, report_path):
    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred)
    save_text(report_path, "Classification Report\n=====================\n\n" + report)
    return report
