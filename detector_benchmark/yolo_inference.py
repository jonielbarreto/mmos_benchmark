import os
import json
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pprint import pprint
from ultralytics import YOLO

def get_model(video):
    return YOLO(f"/data/joniel/DOSS-D/mmos_benchmark/benchmark_results/runs/yolov8s_{video}/weights/best.pt")

def yolo_inference(model, data_path, video):
    metrics = model.val(data=data_path, 
                        split='test', 
                        imgsz=640, 
                        iou=0.5,
                        verbose=True, 
                        save_json=True,
                        project=f"/data/joniel/DOSS-D/mmos_benchmark/benchmark_results/runs/yolov8s_{video}",
                        name="my_test_run",
                        exist_ok=True
                        )
    pprint(metrics.results_dict)

def yolo_to_coco_scaled(gt_dir, orig_w, orig_h, target_w, target_h):
    coco_data = {
        "images": [],
        "annotations": [],
        "categories": [{"id": 1, "name": "1"}, {"id": 2, "name": "2"}]
    }
    
    # Fatores de escala
    sw = target_w / orig_w
    sh = target_h / orig_h
    
    ann_id = 1
    files = sorted([f for f in os.listdir(gt_dir) if f.endswith('.txt')])
    
    for txt_file in files:
        img_id = os.path.splitext(txt_file)[0]
        coco_data["images"].append({"id": img_id, "width": target_w, "height": target_h})
        
        full_path = os.path.join(gt_dir, txt_file)
        if not os.path.exists(full_path) or os.path.getsize(full_path) == 0:
            continue
            
        with open(full_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5: continue
                
                cls, x_c, y_c, bw, bh = map(float, parts)
                
                # 1. Converte YOLO (0-1) para escala Alvo (640)
                width = bw * target_w
                height = bh * target_h
                xmin = (x_c * target_w) - (width / 2)
                ymin = (y_c * target_h) - (height / 2)
                
                coco_data["annotations"].append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": int(cls) + 1, 
                    "bbox": [xmin, ymin, width, height],
                    "area": width * height,
                    "iscrowd": 0
                })
                ann_id += 1
    return coco_data, sw, sh

def coco_results(GT_TXT_DIR, PRED_JSON, ORIG_W=1920, ORIG_H=1080, TARGET_W=640, TARGET_H=640):
    with open(PRED_JSON, 'r') as f:
        raw_preds = json.load(f)

    sw = TARGET_W / ORIG_W
    sh = TARGET_H / ORIG_H

    for p in raw_preds:
        p['image_id'] = str(p['image_id'])
        bx, by, bw, bh = p['bbox']
        p['bbox'] = [bx * sw, by * sh, bw * sw, bh * sh]
        p['area'] = (bw * sw) * (bh * sh)

    gt_dict, _, _ = yolo_to_coco_scaled(GT_TXT_DIR, ORIG_W, ORIG_H, TARGET_W, TARGET_H)
    coco_gt = COCO()
    coco_gt.dataset = gt_dict
    coco_gt.createIndex()

    coco_dt = coco_gt.loadRes(raw_preds)
    coco_eval = COCOeval(coco_gt, coco_dt, 'bbox')
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    stats = coco_eval.stats
    print(f"\n--- MÉTRICAS EM ESCALA 640x640 ---")
    print(f"Geral:  {stats[0]:.4f}")
    print(f"Small:  {stats[3]:.4f}")
    print(f"Medium: {stats[4]:.4f}")
    print(f"Large:  {stats[5]:.4f}")

def main():
    videos  = ["screen", "thermal", "wide", "zoom"]
    for video in videos:
        data_path = f"/data/joniel/DOSS-D/datasets/mmos_benchmark/{video}/data.yaml"
        model = get_model(video)

        yolo_inference(model, data_path, video)
        GT_TXT_DIR = f"/data/joniel/DOSS-D/datasets/mmos_benchmark/{video}/test/labels"
        PRED_JSON  = f"/data/joniel/DOSS-D/mmos_benchmark/benchmark_results/runs/yolov8s_{video}/my_test_run/predictions.json"
        if video == "thermal":
            coco_results(GT_TXT_DIR, PRED_JSON, ORIG_W=640, ORIG_H=512, TARGET_W=640, TARGET_H=640)
        else:
            coco_results(GT_TXT_DIR, PRED_JSON)

if __name__ == '__main__':
    main()