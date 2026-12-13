"""Local, read-only Flask dashboard for completed segmentation evaluations."""

import argparse
import socket
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_file, url_for
from werkzeug.serving import ThreadedWSGIServer

from .config import PROJECT_ROOT, dataset_defaults
from .data_loader import image_path, load_dashboard
from .threshold_loader import load_threshold_dashboard, threshold_overlay

SORTS = {
    "split": ("테스트 목록 순", None, False),
    "filename": ("파일명 순", "filename", False),
    "dice_asc": ("Dice 낮은 순", "dice", False),
    "dice_desc": ("Dice 높은 순", "dice", True),
    "iou_asc": ("IoU 낮은 순", "iou", False),
    "iou_desc": ("IoU 높은 순", "iou", True),
}
PANEL_KINDS = ("prediction", "error", "overlay", "classification")


def create_app(config=None):
    app = Flask(__name__)
    config = config or {}
    app.config.from_mapping(dataset_defaults(Path(config.get("PROJECT_ROOT", PROJECT_ROOT))))
    app.config.update(config)
    data = load_dashboard(app.config)
    names, models = data["names"], data["models"]
    summaries, metrics = data["summaries"], data["metrics"]
    directories = data["directories"]
    allowed_names = frozenset(names)
    experiment = load_threshold_dashboard(app.config, names)
    overlay_names = frozenset(experiment["overlays"])

    def asset(kind, name):
        if name not in allowed_names or kind not in directories:
            return None
        for model in models:
            if kind.startswith(f"{model}_") and model not in summaries:
                return None
        return image_path(directories[kind], name)

    def asset_url(kind, name):
        if asset(kind, name):
            return url_for("image", kind=kind, filename=name)
        return None

    @app.get("/favicon.ico")
    def favicon():
        return app.send_static_file("favicon.svg")

    @app.get("/threshold")
    def threshold_page():
        return render_template("threshold.html", experiment=experiment)

    @app.get("/api/threshold")
    def threshold_api():
        return jsonify(experiment)

    @app.get("/api/threshold/overlay/<filename>")
    def threshold_image(filename):
        if filename not in overlay_names:
            abort(404)
        path = threshold_overlay(Path(app.config["FCN_THRESHOLD_DIR"]), filename)
        if path is None:
            abort(404)
        return png_response(path)

    @app.get("/")
    def index():
        filename = request.args.get("image", names[0] if names else None)
        model = request.args.get("model", "unet")
        compare = request.args.get("compare", "")
        sort = request.args.get("sort", "split")
        if filename is not None and filename not in allowed_names:
            abort(404)
        if model not in models or sort not in SORTS or (compare and compare not in models):
            abort(400)
        if model not in summaries or compare not in summaries or model == compare:
            compare = ""

        position = names.index(filename) if filename else -1
        model_rows = metrics.get(model, {})
        rows = [model_rows[name] for name in names if name in model_rows]
        failure_metric = "iou" if sort.startswith("iou_") else "dice"
        lowest = sorted(rows, key=lambda row: row[failure_metric])[:5]
        _, key, reverse = SORTS[sort]
        if key:
            rows.sort(key=lambda row: row[key], reverse=reverse)
        panels = {
            current: {kind: asset_url(f"{current}_{kind}", filename) for kind in PANEL_KINDS}
            for current in (model, compare) if current
        }
        return render_template(
            "index.html", data=data, filename=filename, model=model, compare=compare,
            sort=sort, sorts=SORTS, rows=rows, lowest=lowest, panels=panels,
            failure_metric=failure_metric,
            previous=names[position - 1] if position > 0 else None,
            following=names[position + 1] if 0 <= position < len(names) - 1 else None,
            position=position + 1,
            original=asset_url("original", filename), ground_truth=asset_url("ground_truth", filename),
        )

    @app.get("/api/status")
    def status():
        return jsonify(dataset=app.config["DATASET"], split=app.config["SPLIT"],
                       image_count=len(names), model_count=len(models),
                       evaluated_model_count=len(summaries), messages=data["messages"], models=models)

    @app.get("/api/models")
    def model_list():
        return jsonify(models=models)

    @app.get("/api/summary")
    def summary():
        return jsonify(models=summaries)

    @app.get("/api/images")
    def images():
        return jsonify(images=names)

    @app.get("/api/images/<filename>/metrics")
    def image_metrics(filename):
        if filename not in allowed_names:
            abort(404)
        return jsonify(filename=filename, models={model: rows[filename] for model, rows in metrics.items()})

    @app.get("/api/image/<kind>/<filename>")
    def image(kind, filename):
        path = asset(kind, filename)
        if path is None:
            abort(404)
        return png_response(path)

    return app


def png_response(path):
    response = send_file(path, mimetype="image/png", conditional=False, etag=False)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


class LocalDashboardServer(ThreadedWSGIServer):
    def server_bind(self):
        # Windows otherwise allows a second server to share a reused address.
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.allow_reuse_address = False
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=5000)
    options = parser.parse_args()
    if not 0 <= options.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    server = LocalDashboardServer("127.0.0.1", options.port, create_app())
    print(f"Dashboard running at http://127.0.0.1:{server.port}/", flush=True)
    server.serve_forever()
