"""
Evaluator for the function minimization example
"""
import sys
import os
import importlib.util
from src.eval import evaluate as evaluate_coco
from src.dataset import ObjectDetectionDataset
from pycocotools.coco import COCO
import traceback
import time
import json
import argparse
from api import ObjectDetectorAPI

def evaluate(program_path, feedback=False):
    """
    Main evaluation function that tests the object detection method
    on a test set of images and calculates the composite performance metric.
    """
    data_k = 50
    data_seed = 42
    start_time = time.time()
    # Load the program
    spec = importlib.util.spec_from_file_location("program", program_path)
    program = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(program)
    # Check if required function exists
    if not hasattr(program, "finetune"):
        return {
            "composite_score": 0.0,
            "error": "Missing finetune function"
        }
    valid_dataset_path = "/share/j_sun/ethan/fish-object-detection/valid"
    train_dataset_path = ObjectDetectorAPI.yolo_get_dataset(data_k, data_seed)
    valid_dataset = ObjectDetectionDataset(valid_dataset_path, use_mask=False)
    mapping ={
        0: 1, 
        1: 2,
        2: 3,
    }
    coco_results = program.finetune(train_dataset_path, valid_dataset, mapping=mapping)
    coco_gt = COCO(os.path.join(valid_dataset_path, "_annotations.coco.json"))
    coco_dt = coco_gt.loadRes(coco_results)
    total_metrics = evaluate_coco(coco_gt, coco_dt, feedback=feedback)
    print(total_metrics["metrics"])
    return total_metrics["metrics"]
    
if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Evaluate an object detection program.")
    parser.add_argument("--program_path", type=str, default="current_program.py", help="Path to the program file.")
    
    args = parser.parse_args()
    #program_path = os.path.join("programs", "current_program.py")

    metrics = evaluate(args.program_path)
    print("[RESULT_JSON]", json.dumps(metrics))

# path = "/Agent-Sci/experiments/fish_detection/fixed_agent/10/programs/current_program.py"
# evaluate(program_path, 10, 42, feedback=False)