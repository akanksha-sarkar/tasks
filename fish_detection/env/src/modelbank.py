import os
import json
import numpy as np

class ModelBank:
    def __init__(self, model_dir="detection/modelbank_new/yolo/finetune", max_size=100):
        self.model_dir = model_dir
        self.model_paths = set()
        self.performance = {}
        self.max_size = max_size
        self.most_recent_model = None
        self.info_path = os.path.join(self.model_dir, "modelbank_info.json")
        self.load()

    def delete_old_models(self):
        pass

    def register_model(self, model_path):
        model_path = str(model_path)
        self.model_paths.add(model_path)
        if model_path not in self.performance:
            self.performance[model_path] = []
        self.most_recent_model = model_path
        self.save()

    def sample_model(self, metric_key="AP@0.5"):
        if not self.model_paths:    
            raise ValueError("No models in modelbank.")
        candidates = {
            path: self.get_mean_performance(path, metric_key) + self.get_variance_performance(path, metric_key)
            for path in self.model_paths if self.performance.get(path)
        }
        if not candidates:
            raise ValueError("No models with performance data.")
        sampled_model = max(candidates, key=candidates.get)
        self.most_recent_model = sampled_model
        return sampled_model

    def log_performance(self, model_path, metric_dict):
        model_path = str(model_path)
        if model_path not in self.performance:
            self.performance[model_path] = []
        self.performance[model_path].append(metric_dict)
        self.most_recent_model = model_path
        self.save()

    def get_all_metrics(self, path):
        return self.performance.get(path, [])

    def get_metric_list(self, path, metric_key="AP@0.5"):
        return [m[metric_key] for m in self.performance.get(path, []) if metric_key in m]

    def get_mean_performance(self, path, metric_key="AP@0.5"):
        vals = self.get_metric_list(path, metric_key)
        return sum(vals) / len(vals) if vals else 0.0

    def get_variance_performance(self, path, metric_key="AP@0.5"):
        vals = self.get_metric_list(path, metric_key)
        return np.var(vals) if vals else 0.0

    def save(self):
        data = {
            "models": [str(p) for p in self.model_paths],
            "performance": {
                str(path): metrics for path, metrics in self.performance.items()
            },
            "most_recent_model": str(self.most_recent_model) if self.most_recent_model else None
        }
        with open(self.info_path, "w") as f:
            json.dump(data, f, indent=2)


    def load(self):
        if os.path.exists(self.info_path):
            with open(self.info_path, "r") as f:
                data = json.load(f)
                self.model_paths = set(data.get("models", []))
                self.performance = data.get("performance", {})
                self.most_recent_model = data.get("most_recent_model")
