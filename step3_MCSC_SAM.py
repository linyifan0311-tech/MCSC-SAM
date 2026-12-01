import torch
import numpy as np
from scipy.ndimage import label, find_objects
import cv2
import sys
import os
import json
from PIL import Image
from torchvision.ops import nms
from ultralytics import YOLO  # 必须安装 ultralytics 库

# 获取当前脚本所在目录
current_dir = os.path.dirname(os.path.abspath(__file__))
# 将 segment_anything_main 所在的路径加入系统环境
sam_path = os.path.join(current_dir, "segment_anything_main")
sys.path.append(sam_path)

from segment_anything_main.segment_anything import sam_model_registry, SamPredictor

# 引入辅助工具
from coordinate_utils import CoordinateProcessor
# 引入 SAM3 相关
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

# 解决大图读取限制
Image.MAX_IMAGE_PIXELS = None


# ================= 1. 配置区域 =================
class Config:
    # 1. 输入数据路径
    image_path = r"I:\baisha\2025.10.27\ground2\train\cropped_polygon_image.png"
    las_path = r"I:\baisha\2025.10.27\ground2\train\inference1\YOLO_result\mask_divide_100\cropped_pointclouds"
    ortho_path = r"I:\baisha\2025.10.27\ground2\cailiao\Visible\caijian_1\cropped_polygon_image.tif"

    # 2. 真实标注路径 (Ground Truth)
    gt_path = r"I:\baisha\2025.10.27\ground2\train\real_mask.png"

    # 【新增】：Labelme 真实框标注路径
    # labelme_json_path = r"I:\baisha\2025.10.27\train\yolo\dataset\output.json"

    # 3. 模型权重
    yolo_model_path = r"I:\experiment\ultralytics-yolo11-main\runs\train-shumu\exp3\weights\best.pt"  # 替换为你的 YOLO 权重路径
    sam1_checkpoint = r"I:\experiment\segment-anything-main\sam_vit_b_01ec64.pth"
    sam1_finetuned_decoder = r"I:\baisha\2025.10.27\ground2\train\result_weight\sam1\dataset1\result_multipoint_t64\best_sam_decoder.pth"

    # 4. 输出路径
    output_dir = r"I:\baisha\2025.10.27\ground2\train\MCSC"
    individual_mask_dir = os.path.join(output_dir, "individual_masks")

    # --- 超参数 ---
    device = "cuda" if torch.cuda.is_available() else "cpu"
    text_prompt = "tree"
    scale = 1.0
    fallback_box_size = 150

    # 特征提取参数 (YOLO & SAM3 共用)
    yolo_conf_threshold = 0.45
    yolo_imgsz = 1280  # YOLO 推理尺寸
    yolo_tile_size = 1280  # 切片大小
    yolo_stride = 320  # 切片步长
    sam_stride = 320

    # 去重参数：中心点距离阈值
    dist_threshold = 100  # 两个框中心点小于150像素则视为同一个目标
    sam_dist_threshold = 150
    # 形态学参数
    morph_kernel_size = 2
    dilate_iter = 2
    # 【新增】：小面积过滤阈值（像素数），面积小于此值的掩码将被直接丢弃
    min_mask_area = 0


os.makedirs(Config.output_dir, exist_ok=True)
os.makedirs(Config.individual_mask_dir, exist_ok=True)


# ================= 2. 阶段 1: YOLO 直接滑动窗口检测 =================
def run_yolo_proposals(image_path):
    print(f"\n[Phase 1] YOLO: 正在执行切片推理以获取特征区域 (Tile Size: {Config.yolo_tile_size})...")
    model = YOLO(Config.yolo_model_path)
    full_image = cv2.imread(image_path)
    H, W = full_image.shape[:2]

    raw_boxes = []
    raw_scores = []

    # 1. 遍历切片
    for y in range(0, H, Config.yolo_stride):
        for x in range(0, W, Config.yolo_stride):
            y2, x2 = min(y + Config.yolo_tile_size, H), min(x + Config.yolo_tile_size, W)
            tile = full_image[y:y2, x:x2]

            # 对小块进行预测
            results = model.predict(tile, conf=Config.yolo_conf_threshold, imgsz=Config.yolo_imgsz,
                                    device=Config.device, verbose=False)

            for r in results:
                if len(r.boxes) > 0:
                    b = r.boxes.xyxy.cpu().numpy()
                    s = r.boxes.conf.cpu().numpy()
                    # 映射回全局坐标
                    b[:, [0, 2]] += x
                    b[:, [1, 3]] += y
                    raw_boxes.append(b)
                    raw_scores.append(s)

    if not raw_boxes:
        print("  - YOLO 未提取到任何候选目标。")
        return np.array([]), np.array([])

    all_boxes = np.concatenate(raw_boxes)
    all_scores = np.concatenate(raw_scores)

    # 2. 基于中心点距离的去重逻辑
    print(f"  - 原始检测框总数: {len(all_boxes)}，正在执行中心点距离去重 (Threshold: {Config.dist_threshold})...")

    centers = np.zeros((len(all_boxes), 2))
    centers[:, 0] = (all_boxes[:, 0] + all_boxes[:, 2]) / 2  # cx
    centers[:, 1] = (all_boxes[:, 1] + all_boxes[:, 3]) / 2  # cy

    # 按置信度从高到低排序
    sort_indices = np.argsort(all_scores)[::-1]
    keep_indices = []
    processed_centers = []

    for idx in sort_indices:
        current_center = centers[idx]
        is_duplicate = False
        for prev_center in processed_centers:
            dist = np.sqrt(np.sum((current_center - prev_center) ** 2))
            if dist < Config.dist_threshold:
                is_duplicate = True
                break

        if not is_duplicate:
            keep_indices.append(idx)
            processed_centers.append(current_center)

    final_boxes = all_boxes[keep_indices]
    final_scores = all_scores[keep_indices]
    print(f"  - YOLO 去重完成，保留有效特征区域: {len(final_boxes)} 个。")

    # === [Phase 1 可视化] ===
    vis_img1 = cv2.imread(image_path)
    for box in final_boxes:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(vis_img1, (x1, y1), (x2, y2), (0, 0, 255), 8)

    vis_path1 = os.path.join(Config.output_dir, "phase1_yolo_boxes.png")
    cv2.imwrite(vis_path1, vis_img1)
    return final_boxes, final_scores


# ================= 3. 阶段 2: SAM3 直接滑动窗口检测 =================
def run_sam3_proposals(image_path, text_prompt):
    print(f"\n[Phase 2] SAM3: 正在执行相同的切片推理以获取特征区域 (Tile Size: {Config.yolo_tile_size})...")

    model = build_sam3_image_model(compile=False)
    merged_weights_path = r"I:\baisha\2025.10.27\ground2\train\result_weight\sam3\dataset1\sam3_lora_full\sam3_merged.pt"
    model.load_state_dict(torch.load(merged_weights_path, map_location=Config.device))
    model = model.to(Config.device)

    processor = Sam3Processor(model)
    full_image = Image.open(image_path).convert("RGB")
    W, H = full_image.size

    raw_boxes = []
    raw_scores = []

    with torch.no_grad():
        # 1. 采用和 YOLO 完全一样的切片遍历方式
        for y in range(0, H, Config.sam_stride):
            for x in range(0, W, Config.sam_stride):
                y2, x2 = min(y + Config.yolo_tile_size, H), min(x + Config.yolo_tile_size, W)
                tile = full_image.crop((x, y, x2, y2))

                inference_state = processor.set_image(tile)
                inference_state = processor.set_text_prompt(state=inference_state, prompt=text_prompt)

                if "boxes" in inference_state and inference_state["boxes"] is not None:
                    l_boxes = inference_state["boxes"]
                    l_scores = inference_state["scores"]
                    if l_boxes.shape[0] > 0:
                        b = l_boxes.cpu().numpy()
                        s = l_scores.cpu().numpy()
                        # 映射回全局坐标
                        b[:, [0, 2]] += x
                        b[:, [1, 3]] += y
                        raw_boxes.append(b)
                        raw_scores.append(s)

    del model, processor
    torch.cuda.empty_cache()

    if not raw_boxes:
        print("  - SAM3 未提取到任何候选目标。")
        return np.array([]), np.array([])

    all_boxes = np.concatenate(raw_boxes)
    all_scores = np.concatenate(raw_scores)

    # 2. SAM3 内部基于中心点距离的去重逻辑
    print(f"  - SAM3 原始检测框总数: {len(all_boxes)}，正在执行内部距离去重...")
    centers = np.zeros((len(all_boxes), 2))
    centers[:, 0] = (all_boxes[:, 0] + all_boxes[:, 2]) / 2
    centers[:, 1] = (all_boxes[:, 1] + all_boxes[:, 3]) / 2

    sort_indices = np.argsort(all_scores)[::-1]
    keep_indices = []
    processed_centers = []

    for idx in sort_indices:
        current_center = centers[idx]
        is_duplicate = False
        for prev_center in processed_centers:
            if np.sqrt(np.sum((current_center - prev_center) ** 2)) < Config.sam_dist_threshold:
                is_duplicate = True
                break
        if not is_duplicate:
            keep_indices.append(idx)
            processed_centers.append(current_center)

    final_boxes = all_boxes[keep_indices]
    final_scores = all_scores[keep_indices]

    print(f"  - SAM3 去重完成，保留有效特征区域: {len(final_boxes)} 个。")

    # === [Phase 2 可视化] ===
    vis_img2 = cv2.imread(image_path)
    for box in final_boxes:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(vis_img2, (x1, y1), (x2, y2), (0, 255, 0), 8)

    vis_path2 = os.path.join(Config.output_dir, "phase2_sam3_boxes.png")
    cv2.imwrite(vis_path2, vis_img2)
    return final_boxes, final_scores


# ================= 3.5 融合阶段: YOLO 与 SAM3 取交集、去重并保留最大框 =================
def merge_and_deduplicate(yolo_boxes, yolo_scores, sam3_boxes, sam3_scores):
    print("\n[Phase 2.5] 融合 YOLO 和 SAM3 检测结果：仅保留共同检测到的目标，并保留面积最大的框...")

    # 如果其中一个模型没有检测到任何目标，交集为空，直接返回空
    if len(yolo_boxes) == 0 or len(sam3_boxes) == 0:
        print("  - YOLO 或 SAM3 未检测到任何目标，无法形成交集，舍弃所有框。")
        return np.array([]), np.array([])

    # 计算 YOLO 和 SAM3 框的中心点
    yolo_centers = np.zeros((len(yolo_boxes), 2))
    yolo_centers[:, 0] = (yolo_boxes[:, 0] + yolo_boxes[:, 2]) / 2
    yolo_centers[:, 1] = (yolo_boxes[:, 1] + yolo_boxes[:, 3]) / 2

    sam3_centers = np.zeros((len(sam3_boxes), 2))
    sam3_centers[:, 0] = (sam3_boxes[:, 0] + sam3_boxes[:, 2]) / 2
    sam3_centers[:, 1] = (sam3_boxes[:, 1] + sam3_boxes[:, 3]) / 2

    # 计算 YOLO 和 SAM3 框的面积 (宽 * 高)
    yolo_areas = (yolo_boxes[:, 2] - yolo_boxes[:, 0]) * (yolo_boxes[:, 3] - yolo_boxes[:, 1])
    sam3_areas = (sam3_boxes[:, 2] - sam3_boxes[:, 0]) * (sam3_boxes[:, 3] - sam3_boxes[:, 1])

    merged_boxes = []
    merged_scores = []

    # 用一个集合记录哪些 SAM3 的框已经被成功匹配，防止一个 SAM3 框被多个 YOLO 框重复匹配
    matched_sam3_indices = set()

    # 1. 第一步：根据距离阈值求交集，同位置保留面积最大的框
    for i, y_center in enumerate(yolo_centers):
        distances = np.sqrt(np.sum((sam3_centers - y_center) ** 2, axis=1))

        # 将已经匹配过的 SAM3 框距离设为无穷大，避免重复匹配
        for j in matched_sam3_indices:
            distances[j] = np.inf

        best_sam3_idx = np.argmin(distances)
        min_dist = distances[best_sam3_idx]

        # 如果距离小于阈值，说明该位置 YOLO 和 SAM3 都检测到了（求交集成功）
        if min_dist < Config.dist_threshold:
            # 比较框的面积，保留面积更大的那个框
            if yolo_areas[i] >= sam3_areas[best_sam3_idx]:
                merged_boxes.append(yolo_boxes[i])
                merged_scores.append(yolo_scores[i])
            else:
                merged_boxes.append(sam3_boxes[best_sam3_idx])
                merged_scores.append(sam3_scores[best_sam3_idx])

            matched_sam3_indices.add(best_sam3_idx)

    merged_boxes = np.array(merged_boxes) if len(merged_boxes) > 0 else np.array([])
    merged_scores = np.array(merged_scores) if len(merged_scores) > 0 else np.array([])

    print(f"  - 交集匹配完成，初步保留双重确认的目标框: {len(merged_boxes)} 个。")

    # 2. 第二步：【新增】计算覆盖率，剔除“大框套小框”中的小框
    if len(merged_boxes) > 1:
        print("  - 正在执行覆盖率去重（剔除被覆盖 > 50% 的内部小框）...")

        # 重新计算保留下来的框的面积
        merged_areas = (merged_boxes[:, 2] - merged_boxes[:, 0]) * (merged_boxes[:, 3] - merged_boxes[:, 1])

        # 按照面积从大到小排序，确保遍历时我们优先保留大框
        sort_idx = np.argsort(merged_areas)[::-1]
        merged_boxes = merged_boxes[sort_idx]
        merged_scores = merged_scores[sort_idx]
        merged_areas = merged_areas[sort_idx]

        keep_indices = []
        for i in range(len(merged_boxes)):
            keep = True
            for j in keep_indices:
                # 计算当前框 i 和 已保留的较大框 j 的交集坐标
                xx1 = max(merged_boxes[i, 0], merged_boxes[j, 0])
                yy1 = max(merged_boxes[i, 1], merged_boxes[j, 1])
                xx2 = min(merged_boxes[i, 2], merged_boxes[j, 2])
                yy2 = min(merged_boxes[i, 3], merged_boxes[j, 3])

                w = max(0, xx2 - xx1)
                h = max(0, yy2 - yy1)
                inter_area = w * h

                # 计算覆盖率：交集面积 / 较小框(即当前框 i) 的面积
                # 如果这个小框有一半以上的面积被大框包裹，就将它舍弃
                if inter_area / merged_areas[i] > 0.5:
                    keep = False
                    break

            if keep:
                keep_indices.append(i)

        merged_boxes = merged_boxes[keep_indices]
        merged_scores = merged_scores[keep_indices]
        print(f"  - 覆盖率去重完成，最终保留有效框: {len(merged_boxes)} 个。")

    # === [Phase 2.5 可视化] ===
    vis_img_merged = cv2.imread(Config.image_path)
    if len(merged_boxes) > 0:
        for box in merged_boxes:
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(vis_img_merged, (x1, y1), (x2, y2), (255, 165, 0), 8)  # 橙色表示最终融合框

    vis_path_merged = os.path.join(Config.output_dir, "phase2_5_merged_intersection_boxes.png")
    cv2.imwrite(vis_path_merged, vis_img_merged)

    return merged_boxes, merged_scores


# ================= 4. 阶段 3: 结合点云补偿漏检 (融合 IoU 召回与严密规则校验) =================
def match_prompts_refined(points, merged_boxes, merged_scores, fallback_size, img_w, img_h, yolo_boxes=None,
                          yolo_scores=None, sam3_boxes=None, sam3_scores=None):
    print(f"\n[Phase 3] 点云补偿: 融合检测框({len(merged_boxes)}个)与 LiDAR 空间特征，执行 IoU 召回与规则校验...")

    final_prompts = []
    used_point_indices = set()

    # --- 1. 建立召回候选池 ---
    recall_boxes, recall_scores = [], []
    if yolo_boxes is not None and len(yolo_boxes) > 0:
        recall_boxes.append(yolo_boxes)
        recall_scores.append(yolo_scores)
    if sam3_boxes is not None and len(sam3_boxes) > 0:
        recall_boxes.append(sam3_boxes)
        recall_scores.append(sam3_scores)

    if len(recall_boxes) > 0:
        master_boxes = np.vstack(recall_boxes)
        master_scores = np.concatenate(recall_scores)
        master_areas = (master_boxes[:, 2] - master_boxes[:, 0]) * (master_boxes[:, 3] - master_boxes[:, 1])
    else:
        master_boxes = np.array([])

    boxes_pending_verification = []
    point_to_big_box = {}

    sort_idx = np.argsort(merged_scores)[::-1] if len(merged_scores) > 0 else []
    sorted_boxes = merged_boxes[sort_idx] if len(merged_boxes) > 0 else []
    sorted_scores = merged_scores[sort_idx] if len(merged_scores) > 0 else []

    # 继承 MCSC 的掩码标记机制
    processed_mask = np.zeros((img_h // 10, img_w // 10), dtype=bool)

    # --- 2. 判定大框内的点云数量，决定直接保留或触发拆解 ---
    for b_idx, box in enumerate(sorted_boxes):
        x1, y1, x2, y2 = box
        cx, cy = int((x1 + x2) / 20), int((y1 + y2) / 20)

        if processed_mask[min(cy, processed_mask.shape[0] - 1), min(cx, processed_mask.shape[1] - 1)]:
            continue

        in_box = (points[:, 0] >= x1) & (points[:, 0] <= x2) & \
                 (points[:, 1] >= y1) & (points[:, 1] <= y2)
        matched_indices = np.where(in_box)[0]
        pts_count = len(matched_indices)

        if pts_count <= 1:
            # 单一点云，直接保留
            final_prompts.append({
                "box": box,
                "points": points[matched_indices] if pts_count > 0 else None,
                "labels": np.ones(pts_count) if pts_count > 0 else None,
                "score": sorted_scores[b_idx],
                "source": "merged_kept"
            })
            for p_idx in matched_indices: used_point_indices.add(p_idx)
        else:
            # >=2 个点，触发拆解
            boxes_pending_verification.append({
                "box": box,
                "score": sorted_scores[b_idx],
                "points": points[matched_indices]
            })
            for p_idx in matched_indices:
                point_to_big_box[p_idx] = box

        processed_mask[int(y1 / 10):int(y2 / 10), int(x1 / 10):int(x2 / 10)] = True

    # --- 3. 未匹配点云（及待拆解点云）的 Max IoU 召回或映射 ---
    owned_points = {i: [] for i in range(len(master_boxes))} if len(master_boxes) > 0 else {}
    fallback_prompts = []

    for p_idx, pt in enumerate(points):
        if p_idx in used_point_indices:
            continue

        if len(master_boxes) > 0:
            in_boxes = (master_boxes[:, 0] <= pt[0]) & (master_boxes[:, 2] >= pt[0]) & \
                       (master_boxes[:, 1] <= pt[1]) & (master_boxes[:, 3] >= pt[1])
            valid_indices = np.where(in_boxes)[0]

            if len(valid_indices) > 0:
                if p_idx in point_to_big_box:
                    # 原大框内部点，执行排他性 Max IoU 召回
                    big_box = point_to_big_box[p_idx]
                    candidate_indices = [idx for idx in valid_indices if not np.allclose(master_boxes[idx], big_box)]

                    if len(candidate_indices) > 0:
                        cand_boxes = master_boxes[candidate_indices]
                        xx1 = np.maximum(cand_boxes[:, 0], big_box[0])
                        yy1 = np.maximum(cand_boxes[:, 1], big_box[1])
                        xx2 = np.minimum(cand_boxes[:, 2], big_box[2])
                        yy2 = np.minimum(cand_boxes[:, 3], big_box[3])
                        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
                        cand_areas = master_areas[candidate_indices]
                        big_area = (big_box[2] - big_box[0]) * (big_box[3] - big_box[1])
                        ious = inter / (cand_areas + big_area - inter + 1e-6)
                        best_idx = candidate_indices[np.argmax(ious)]
                    else:
                        best_idx = valid_indices[0]
                    owned_points[best_idx].append(pt)
                else:
                    # 游离点，优先取置信度最高的候选框
                    best_idx = valid_indices[np.argmax(master_scores[valid_indices])]
                    owned_points[best_idx].append(pt)
            else:
                # 距离最近的候选框映射容错
                centers = np.column_stack(((master_boxes[:, 0] + master_boxes[:, 2]) / 2,
                                           (master_boxes[:, 1] + master_boxes[:, 3]) / 2))
                dists = np.sum((centers - pt) ** 2, axis=1)
                best_idx = np.argmin(dists)
                owned_points[best_idx].append(pt)
        else:
            # 极端异常兜底
            f_box = np.array([max(0, pt[0] - fallback_size), max(0, pt[1] - fallback_size),
                              min(img_w, pt[0] + fallback_size), min(img_h, pt[1] + fallback_size)])
            fallback_prompts.append({
                "box": f_box, "points": np.array([pt]), "labels": np.array([1]),
                "score": 0.50, "source": "fallback"
            })

    # 将召回框汇入 final_prompts
    if len(master_boxes) > 0:
        for i, box in enumerate(master_boxes):
            pts = owned_points[i]
            if len(pts) > 0:
                final_prompts.append({
                    "box": box, "points": np.array(pts), "labels": np.ones(len(pts)),
                    "score": master_scores[i], "source": "recalled"
                })
    final_prompts.extend(fallback_prompts)

    # --- 4. 基于 Rule 1-4 的多维联合校验判定是否恢复大框 ---
    verified_prompts = []
    prompts_to_remove = set()
    subbox_iomin_threshold = 0.4
    coverage_threshold = 0.8

    for big_target in boxes_pending_verification:
        big_box = big_target["box"]
        orig_points = big_target["points"]
        big_area = (big_box[2] - big_box[0]) * (big_box[3] - big_box[1])

        sub_boxes = []
        sub_box_indices = []

        for idx, fp in enumerate(final_prompts):
            if idx in prompts_to_remove or fp.get("source") == "merged_kept":
                continue
            is_child = False
            if fp["points"] is not None:
                for pt in fp["points"]:
                    for opt in orig_points:
                        if np.allclose(pt, opt):
                            is_child = True
                            break
                    if is_child: break
            if is_child:
                sub_boxes.append(fp["box"])
                sub_box_indices.append(idx)

        restore_big_box = False

        # Rule 3
        if len(sub_boxes) <= 1:
            restore_big_box = True
        else:
            # Rule 1
            max_iomin = 0.0
            for i in range(len(sub_boxes)):
                for j in range(i + 1, len(sub_boxes)):
                    b1, b2 = sub_boxes[i], sub_boxes[j]
                    xx1, yy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
                    xx2, yy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
                    inter = max(0, xx2 - xx1) * max(0, yy2 - yy1)
                    area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
                    area2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
                    iomin = inter / (min(area1, area2) + 1e-6)
                    if iomin > max_iomin: max_iomin = iomin

            if max_iomin >= subbox_iomin_threshold:
                restore_big_box = True
            else:
                # Rule 2 & 4
                mask = np.zeros((img_h, img_w), dtype=np.uint8)
                for sb in sub_boxes:
                    mask[max(0, int(sb[1])):min(img_h, int(sb[3])), max(0, int(sb[0])):min(img_w, int(sb[2]))] = 1
                big_mask = np.zeros((img_h, img_w), dtype=np.uint8)
                big_mask[max(0, int(big_box[1])):min(img_h, int(big_box[3])),
                max(0, int(big_box[0])):min(img_w, int(big_box[2]))] = 1

                coverage_ratio = np.sum(cv2.bitwise_and(mask, big_mask)) / (big_area + 1e-6)

                if coverage_ratio >= coverage_threshold:
                    sub_areas = [(sb[2] - sb[0]) * (sb[3] - sb[1]) for sb in sub_boxes]
                    min_area = min(sub_areas)
                    max_area = max(sub_areas)
                    if min_area == 0 or (max_area / min_area) >= 1.5:
                        restore_big_box = True

        # 决断执行：强制保证“大框”与“小框”绝对互斥
        if restore_big_box:
            # 1. 如果恢复大框，彻底剔除所有相关小框
            print(f"    * 判定为单一目标，恢复使用大框: {big_box}")
            for idx in sub_box_indices:
                prompts_to_remove.add(idx)

            verified_prompts.append({
                "box": big_box,
                "points": orig_points,
                "labels": np.ones(len(orig_points)),
                "score": big_target["score"],
                "source": "merged_restored"
            })
        else:
            # 2. 【核心修正】：如果不恢复大框（确认拆解），彻底排查并封杀大框残留
            print(f"    * 判定为多目标并列，使用拆解小框，强制剔除大框残留...")
            for idx in sub_box_indices:
                # 如果混入的小框坐标与大框完全一致，强制拦截！
                if np.allclose(final_prompts[idx]["box"], big_box):
                    prompts_to_remove.add(idx)

                    # 为了不让这个点云丢失，给它生成一个纯粹的局部小补偿框
                    pts = final_prompts[idx]["points"]
                    for pt in pts:
                        f_box = np.array([max(0, pt[0] - fallback_size), max(0, pt[1] - fallback_size),
                                          min(img_w, pt[0] + fallback_size), min(img_h, pt[1] + fallback_size)])
                        verified_prompts.append({
                            "box": f_box,
                            "points": np.array([pt]),
                            "labels": np.array([1]),
                            "score": final_prompts[idx]["score"],
                            "source": "forced_fallback_small"
                        })

    # 汇入最终的合法框（被剔除的小框或被拦截的大框残留都不会进入）
    for idx, fp in enumerate(final_prompts):
        if idx not in prompts_to_remove:
            verified_prompts.append(fp)

    verified_prompts.sort(key=lambda x: x["score"], reverse=True)
    print(f"  - 校验补偿完毕，最终提取的高精度目标合计: {len(verified_prompts)} 个")

    # === [Phase 3 可视化] ===
    vis_img3 = cv2.imread(Config.image_path)
    if vis_img3 is not None:
        for item in verified_prompts:
            box = item["box"]
            x1, y1, x2, y2 = map(int, box)

            # 使用颜色区分来源，方便 debug
            color = (255, 0, 0)
            if item.get("source") == "merged_restored":
                color = (0, 165, 255)  # 橙色: 恢复的大框
            elif item.get("source") == "merged_kept":
                color = (0, 255, 0)  # 绿色: 正常保留的框

            cv2.rectangle(vis_img3, (x1, y1), (x2, y2), color, 8)
            if item["points"] is not None:
                for pt in item["points"]:
                    px, py = map(int, pt)
                    cv2.circle(vis_img3, (px, py), 10, (0, 255, 255), -1)

        vis_path3 = os.path.join(Config.output_dir, "phase3_points_and_boxes.png")
        cv2.imwrite(vis_path3, vis_img3)

    return verified_prompts


# ================= 5. 阶段 4: SAM1 精准分割 =================
def run_segmentation_v5(image_path, prompts):
    print("\n[Phase 4] SAM1: 正在执行高性能实例级重组与像素级分割 (完美无损缝合版)...")
    sam = sam_model_registry["vit_b"](checkpoint=Config.sam1_checkpoint).to(Config.device)
    state_dict = torch.load(Config.sam1_finetuned_decoder, map_location=Config.device)
    fixed_sd = {k.replace('mask_decoder.', ''): v for k, v in state_dict.items() if 'mask_decoder.' in k}
    sam.mask_decoder.load_state_dict(fixed_sd if fixed_sd else state_dict, strict=False)
    predictor = SamPredictor(sam)

    full_img = cv2.imread(image_path)
    full_img_rgb = cv2.cvtColor(full_img, cv2.COLOR_BGR2RGB)
    H, W = full_img.shape[:2]

    # 步骤 1：收集所有预测框的掩码与【原始预测框坐标】
    raw_masks_info = []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (Config.morph_kernel_size, Config.morph_kernel_size))

    for i, item in enumerate(prompts):
        box = item["box"].astype(int)  # 原始预测框
        box_w, box_h = box[2] - box[0], box[3] - box[1]
        # pad = max(60, int(max(box_w, box_h) * 0.5))
        pad = int(max(box_w, box_h) * 0.5)
        x1_c, y1_c = max(0, box[0] - pad), max(0, box[1] - pad)
        x2_c, y2_c = min(W, box[2] + pad), min(H, box[3] + pad)
        crop_img = full_img_rgb[y1_c:y2_c, x1_c:x2_c]
        if crop_img.size == 0: continue

        predictor.set_image(crop_img)

        if item["points"] is not None:
            pos_pts = item["points"] - np.array([x1_c, y1_c])
        else:
            pos_pts = np.array([[(box[0] + box[2]) / 2 - x1_c, (box[1] + box[3]) / 2 - y1_c]])

        pos_labels = np.ones(len(pos_pts))

        final_pts = pos_pts.astype(np.float32)
        final_labels = pos_labels.astype(np.int32)
        in_box = np.array([box[0] - x1_c, box[1] - y1_c, box[2] - x1_c, box[3] - y1_c])

        masks, _, _ = predictor.predict(
            point_coords=final_pts,
            point_labels=final_labels,
            box=in_box,
            multimask_output=False
        )

        m = masks[0].astype(np.uint8)

        n, l, s, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n > 1:
            m = (l == (1 + np.argmax(s[1:, 4]))).astype(np.uint8)

        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
        m = cv2.dilate(m, kernel, iterations=Config.dilate_iter)

        pts = cv2.findNonZero(m)
        if pts is None: continue
        global_pts = pts + np.array([x1_c, y1_c])
        gx, gy, gw, gh = cv2.boundingRect(global_pts)

        raw_masks_info.append({
            'pts': global_pts,
            'area': cv2.countNonZero(m),
            'box': (gx, gy, gw, gh),
            'pred_box': box,  # 【保存原始预测框】：用于后续严格判定重叠/紧贴
            'is_merged': False
        })

    # 步骤 2：基于原始预测框预检与【无损定向缝合】
    final_instances = []
    circle_solidity_thresh = 0.5
    max_pred_gap = 15.0  # 预测框容许的最大缝隙，15意味着必须重叠或非常紧贴

    for info in raw_masks_info:
        merged = False
        px1, py1, px2, py2 = info['pred_box']

        for i, fin in enumerate(final_instances):
            fx1, fy1, fx2, fy2 = fin['pred_box']

            # 【改进1】：直接使用原始预测框计算边缘距离
            gap_x = max(0, max(px1 - fx2, fx1 - px2))
            gap_y = max(0, max(py1 - fy2, fy1 - py2))

            # 如果预测框没有重叠，且间距大于设定值，绝对不是同树，秒踢出！
            if gap_x > max_pred_gap or gap_y > max_pred_gap:
                continue

            # 预测框紧贴或重叠，开始最小外接圆测试
            union_pts = np.vstack([fin['pts'], info['pts']])
            (cx, cy), radius = cv2.minEnclosingCircle(union_pts)
            circle_area = np.pi * (radius ** 2)

            if circle_area > 0 and (info['area'] + fin['area']) / circle_area > circle_solidity_thresh:

                # 【改进2】：执行无损定向缝合，绝对不超掩码外圈
                ux, uy, uw, uh = cv2.boundingRect(union_pts)
                pad = int(radius * 0.5) + 15
                local_w, local_h = uw + pad * 2, uh + pad * 2

                local_A = np.zeros((local_h, local_w), dtype=np.uint8)
                local_B = np.zeros((local_h, local_w), dtype=np.uint8)

                ptsA = fin['pts'] - np.array([ux - pad, uy - pad])
                ptsB = info['pts'] - np.array([ux - pad, uy - pad])

                local_A[ptsA[:, 0, 1], ptsA[:, 0, 0]] = 255
                local_B[ptsB[:, 0, 1], ptsB[:, 0, 0]] = 255
                combined = cv2.bitwise_or(local_A, local_B)

                # 构建“合法桥接区”：分别膨胀 A 和 B 然后取交集，该交集只存在于两者的中间缝隙！
                d_size = int(radius * 0.4)
                d_size = d_size if d_size % 2 == 1 else d_size + 1
                d_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d_size, d_size))

                zone_A = cv2.dilate(local_A, d_kernel)
                zone_B = cv2.dilate(local_B, d_kernel)
                valid_gap_zone = cv2.bitwise_and(zone_A, zone_B)

                # 强力闭运算，尽情跨越鸿沟
                c_size = int(max(radius * 0.6, 21))
                c_size = c_size if c_size % 2 == 1 else c_size + 1
                c_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (c_size, c_size))
                closed = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, c_kernel)

                # 【魔法核心】：用异或求出闭运算“新增”的像素，然后用交集区进行严格裁剪
                added_pixels = cv2.bitwise_xor(closed, combined)
                bridge = cv2.bitwise_and(added_pixels, valid_gap_zone)

                # 将裁剪后的纯净“桥梁”与原始掩码无损合并
                new_combined = cv2.bitwise_or(combined, bridge)

                # 提取合并后新生成的点云坐标
                new_local_pts = cv2.findNonZero(new_combined)
                if new_local_pts is not None:
                    new_global_pts = new_local_pts + np.array([ux - pad, uy - pad])
                else:
                    new_global_pts = union_pts

                # 合并预测框，用于可能发生的连锁合并
                new_px1, new_py1 = min(px1, fx1), min(py1, fy1)
                new_px2, new_py2 = max(px2, fx2), max(py2, fy2)
                nx, ny, nw, nh = cv2.boundingRect(new_global_pts)

                final_instances[i] = {
                    'pts': new_global_pts,
                    'area': cv2.countNonZero(new_combined),
                    'box': (nx, ny, nw, nh),
                    'pred_box': [new_px1, new_py1, new_px2, new_py2],
                    'is_merged': True
                }
                merged = True
                break

        if not merged:
            final_instances.append(info)

    # ======== 【新增】：在缝合完成后，集中剔除面积过小的无效区域 ========
    final_instances = [fin for fin in final_instances if fin['area'] >= Config.min_mask_area]
    # ======================================================================

    # 步骤 3：分配独立 ID 放置全局画布 (因为缝合已在阶段 2 完美完成，这里只需纯净绘制)
    instance_mask = np.zeros((H, W), dtype=np.int32)
    binary_mask = np.zeros((H, W), dtype=np.uint8)

    for idx, fin in enumerate(final_instances):
        instance_id = idx + 1  # 过滤后再 enumerate，保证 instance_id 依然是完美连续的
        pts = fin['pts']
        x, y, w, h = fin['box']

        pad = 5
        local_w, local_h = w + pad * 2, h + pad * 2
        local_m = np.zeros((local_h, local_w), dtype=np.uint8)

        local_pts = pts - np.array([x - pad, y - pad])
        py = np.clip(local_pts[:, 0, 1], 0, local_h - 1)
        px = np.clip(local_pts[:, 0, 0], 0, local_w - 1)
        local_m[py, px] = 255

        # 填补掩码内可能存在的全封闭小孔洞 (如甜甜圈洞)，此操作绝不改变外边缘形状
        contours, _ = cv2.findContours(local_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(local_m, contours, -1, 255, thickness=cv2.FILLED)

        # 安全计算全局放置边界
        gy1, gy2 = y - pad, y - pad + local_h
        gx1, gx2 = x - pad, x - pad + local_w

        valid_gy1, valid_gy2 = max(0, gy1), min(H, gy2)
        valid_gx1, valid_gx2 = max(0, gx1), min(W, gx2)

        ly1, ly2 = valid_gy1 - gy1, local_h - (gy2 - valid_gy2)
        lx1, lx2 = valid_gx1 - gx1, local_w - (gx2 - valid_gx2)

        if valid_gy2 > valid_gy1 and valid_gx2 > valid_gx1:
            valid_local = local_m[ly1:ly2, lx1:lx2]
            target_region = instance_mask[valid_gy1:valid_gy2, valid_gx1:valid_gx2]

            # 使用 target_region == 0 防止越界重叠覆盖
            paste_mask = (valid_local > 0) & (target_region == 0)
            target_region[paste_mask] = instance_id
            binary_mask[valid_gy1:valid_gy2, valid_gx1:valid_gx2][paste_mask] = 1

        single_mask = np.zeros((H, W), dtype=np.uint8)
        single_mask[instance_mask == instance_id] = 255
        cv2.imwrite(os.path.join(Config.individual_mask_dir, f"tree_{instance_id:03d}.png"), single_mask)

    vis_path4 = os.path.join(Config.output_dir, "phase4_raw_binary_mask.png")
    cv2.imwrite(vis_path4, binary_mask * 255)

    return instance_mask


def evaluate_and_visualize(pred_mask, image_path, gt_path, pred_boxes=None, pred_scores=None):
    print("\n[Phase 5] 计算完整评估指标并保存...")
    img = cv2.imread(image_path)
    H, W = img.shape[:2]

    # 初始化所有指标
    px_p, px_r, px_iou, px_dice, miou = 0.0, 0.0, 0.0, 0.0, 0.0
    ins_p, ins_r, ins_dice, oIoU = 0.0, 0.0, 0.0, 0.0
    ap10_box, ap50_box, ap50_95_box = 0.0, 0.0, 0.0
    gt_num, pd_num = 0, 0

    if os.path.exists(gt_path):
        gt = np.array(Image.open(gt_path).convert("L").resize((W, H), Image.NEAREST))
        gt_b, pd_b = (gt > 127).astype(np.uint8), (pred_mask > 0).astype(np.uint8)

        # ---------------- 1. 像素级 (Pixel-Level) 指标 ----------------
        tp_px = np.logical_and(pd_b == 1, gt_b == 1).sum()
        fp_px = np.logical_and(pd_b == 1, gt_b == 0).sum()
        fn_px = np.logical_and(pd_b == 0, gt_b == 1).sum()
        tn_px = np.logical_and(pd_b == 0, gt_b == 0).sum()

        px_p = tp_px / (tp_px + fp_px + 1e-6)
        px_r = tp_px / (tp_px + fn_px + 1e-6)
        px_iou = tp_px / (tp_px + fp_px + fn_px + 1e-6)
        px_dice = 2 * tp_px / (2 * tp_px + fp_px + fn_px + 1e-6)

        iou_bg = tn_px / (tn_px + fp_px + fn_px + 1e-6)
        miou = (px_iou + iou_bg) / 2

        # ---------------- 2. 连通域标记与交集矩阵计算 ----------------
        gt_labeled, gt_num = label(gt_b)

        # 修复：不再使用 label 重新划分，直接沿用已经包含独立 ID 的实例掩码
        pd_labeled = pred_mask.astype(np.int32)

        # 修复：根据最大 ID 值确定预测目标的数量，防止因掩码完全被覆盖导致的索引越界
        pd_num = pd_labeled.max() if pd_labeled.size > 0 else 0
        overlap_threshold = 0.5  # 严格的实例级分割 IoU 匹配阈值

        # 提前计算两两实例间的真实分割 IoU 矩阵，供对象级指标和 oIoU 共用
        iou_matrix_mask = np.zeros((pd_num, gt_num))

        if gt_num > 0 and pd_num > 0:
            pd_flat = pd_labeled.ravel().astype(np.int64)
            gt_flat = gt_labeled.ravel().astype(np.int64)
            pd_areas = np.bincount(pd_flat)[1:]
            gt_areas = np.bincount(gt_flat)[1:]
            max_gt_label = gt_num + 1
            combined = pd_flat * max_gt_label + gt_flat
            counts = np.bincount(combined)
            non_zeros = np.nonzero(counts)[0]

            intersection_matrix = np.zeros((pd_num, gt_num))
            for val in non_zeros:
                p_idx = val // max_gt_label
                g_idx = val % max_gt_label
                if p_idx > 0 and g_idx > 0:
                    intersection_matrix[p_idx - 1, g_idx - 1] = counts[val]

            union_matrix = pd_areas[:, None] + gt_areas[None, :] - intersection_matrix
            iou_matrix_mask = np.divide(intersection_matrix, union_matrix, out=np.zeros_like(intersection_matrix),
                                        where=union_matrix != 0)

            # ---------------- 3. 计算 oIoU (Object-level IoU) ----------------
            max_ious_per_gt = np.max(iou_matrix_mask, axis=0)
            oIoU = np.mean(max_ious_per_gt)

        # ---------------- 4. 【修正后】对象级 (Instance-Level) P/R/F1 指标 ----------------
        # 修正逻辑：建立排他性的一对一匹配。一个 GT 实例最多只能被一个预测实例匹配成功。
        if gt_num > 0 and pd_num > 0:
            tp_inst_count = 0
            matched_gt_indices = set()

            # 按照预测实例的面积从大到小排序（或置信度），这里推荐面积，确保优先匹配主连通域
            pd_areas_for_sort = (pd_areas if 'pd_areas' in locals() else np.bincount(pd_labeled.ravel())[1:])
            sort_pd_indices = np.argsort(pd_areas_for_sort)[::-1]  # 降序索引 (0 到 pd_num-1)

            for p_idx in sort_pd_indices:
                ious = iou_matrix_mask[p_idx]
                best_gt_idx = np.argmax(ious)
                best_iou = ious[best_gt_idx]

                # 只有当两个独立实例的分割 IoU 达到阈值，且该 GT 未被其他预测占用时，才算真正匹配成功 (TP)
                if best_iou >= overlap_threshold:
                    if best_gt_idx not in matched_gt_indices:
                        tp_inst_count += 1
                        matched_gt_indices.add(best_gt_idx)

            # 严格计算对象级 Precision, Recall 与 F1-Score (Dice)
            ins_p = tp_inst_count / (pd_num + 1e-6)
            ins_r = tp_inst_count / (gt_num + 1e-6)
            ins_dice = 2 * (ins_p * ins_r) / (ins_p + ins_r + 1e-6)
        else:
            ins_p = 0.0
            ins_r = 0.0
            ins_dice = 0.0

        # ---------------- 5. 基于真实掩码提取的 Bounding Box AP 评估 ----------------
        if pred_boxes is not None and len(pred_boxes) > 0 and gt_num > 0:
            print("\n  - [Mask-to-Box] 正在从 Ground Truth 掩码中直接提取真实外接矩形框...")

            gt_boxes = []
            slices = find_objects(gt_labeled)
            for slc in slices:
                if slc is not None:
                    y1, y2 = slc[0].start, slc[0].stop
                    x1, x2 = slc[1].start, slc[1].stop
                    gt_boxes.append([x1, y1, x2, y2])

            gt_boxes = np.array(gt_boxes)
            print(f"  - 成功从真实掩码中精确提取了 {len(gt_boxes)} 个目标框。")

            # --- [诊断可视化] ---
            debug_vis = img.copy()
            for gb in gt_boxes:
                cv2.rectangle(debug_vis, (int(gb[0]), int(gb[1])), (int(gb[2]), int(gb[3])), (0, 255, 0), 8)
            for pb in pred_boxes:
                cv2.rectangle(debug_vis, (int(pb[0]), int(pb[1])), (int(pb[2]), int(pb[3])), (0, 0, 255), 8)
            cv2.imwrite(os.path.join(Config.output_dir, "debug_mask_boxes_vs_pred.png"), debug_vis)

            # --- 计算 Box IoU 矩阵 ---
            lt = np.maximum(pred_boxes[:, None, :2], gt_boxes[:, :2])
            rb = np.minimum(pred_boxes[:, None, 2:], gt_boxes[:, 2:])
            wh = np.clip(rb - lt, 0, None)
            inter = wh[:, :, 0] * wh[:, :, 1]
            area_pred = (pred_boxes[:, 2] - pred_boxes[:, 0]) * (pred_boxes[:, 3] - pred_boxes[:, 1])
            area_gt = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])
            union = area_pred[:, None] + area_gt - inter
            box_iou_matrix = inter / (union + 1e-6)

            # 按置信度降序排序
            sort_idx = np.argsort(pred_scores)[::-1]
            sorted_box_iou_matrix = box_iou_matrix[sort_idx]

            def compute_box_ap_auc(iou_thresh):
                tp = np.zeros(len(pred_boxes))
                fp = np.zeros(len(pred_boxes))
                matched_gt = set()

                for i in range(len(pred_boxes)):
                    ious = sorted_box_iou_matrix[i]
                    best_gt_idx = np.argmax(ious)
                    best_iou = ious[best_gt_idx]

                    if best_iou >= iou_thresh:
                        if best_gt_idx not in matched_gt:
                            tp[i] = 1
                            matched_gt.add(best_gt_idx)
                        else:
                            fp[i] = 1  # 重复检测
                    else:
                        fp[i] = 1  # 误检

                acc_tp = np.cumsum(tp)
                acc_fp = np.cumsum(fp)
                recalls = acc_tp / len(gt_boxes)
                precisions = acc_tp / (acc_tp + acc_fp + 1e-6)

                mrec = np.concatenate(([0.], recalls, [1.]))
                mpre = np.concatenate(([0.], precisions, [0.]))
                for i in range(mpre.size - 1, 0, -1):
                    mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
                i_idx = np.where(mrec[1:] != mrec[:-1])[0]
                return np.sum((mrec[i_idx + 1] - mrec[i_idx]) * mpre[i_idx + 1])

            # 计算 AP
            ap10_box = compute_box_ap_auc(0.10)
            ap50_box = compute_box_ap_auc(0.50)
            ap_scores_box = [compute_box_ap_auc(th) for th in np.arange(0.50, 1.00, 0.05)]
            ap50_95_box = np.mean(ap_scores_box)

        else:
            print("  ! 提示: 检测框为空或真实掩码为空，跳过 Box AP 评估。")

        # ---------------- 6. 打印与保存结果 ----------------
        metrics_text = (
            f"=== 评估报告 (Evaluation Report) ===\n\n"
            f"[Pixel-Level Metrics] (像素级指标)\n"
            f"  - Pixel Precision (P) : {px_p:.4f}\n"
            f"  - Pixel Recall (R)    : {px_r:.4f}\n"
            f"  - Pixel IoU           : {px_iou:.4f}\n"
            f"  - mIoU                : {miou:.4f}\n"
            f"  - Pixel Dice          : {px_dice:.4f}\n\n"
            f"[Instance-Level Metrics] (掩码对象级 - 已修正为严格排他匹配)\n"
            f"  - Total GT Objects    : {gt_num}\n"
            f"  - Total Pred Objects  : {pd_num}\n"
            f"  - Instance Precision  : {ins_p:.4f}\n"
            f"  - Instance Recall     : {ins_r:.4f}\n"
            f"  - oIoU (Object IoU)   : {oIoU:.4f}\n"
            f"  - Instance Dice (F1)  : {ins_dice:.4f}\n\n"
            f"[Detection Box Metrics] (预测框 vs 掩码衍生框 AP)\n"
            f"  - Box AP@10 (低容忍度对照): {ap10_box:.4f}\n"
            f"  - Box AP@50               : {ap50_box:.4f}\n"
            f"  - Box AP@50:95            : {ap50_95_box:.4f}\n"
        )
        print(metrics_text)

        with open(os.path.join(Config.output_dir, "metrics.txt"), "w", encoding="utf-8") as f:
            f.write(metrics_text)
    else:
        print("  ! 警告: 未找到 Ground Truth 文件，无法计算评估指标。")

    # ---------------- 7. 可视化叠加图 ----------------
    vis = img.copy()
    mask_px = (pred_mask * 255).astype(np.uint8)
    color_l = np.zeros_like(img)
    color_l[:, :, 1] = mask_px
    vis[mask_px > 0] = cv2.addWeighted(img[mask_px > 0], 0.5, color_l[mask_px > 0], 0.5, 0)

    cv2.putText(vis, f"mIoU: {miou:.2f}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
    cv2.putText(vis, f"oIoU: {oIoU:.2f}", (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
    cv2.putText(vis, f"Box-AP10: {ap10_box:.2f}", (30, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
    cv2.putText(vis, f"Box-AP50: {ap50_box:.2f}", (30, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)

    cv2.imwrite(os.path.join(Config.output_dir, "visual_comparison.png"), vis)


# ================= 7. 主程序入口 =================
def main():
    # 1. 提取 YOLO 区域
    yolo_boxes, yolo_scores = run_yolo_proposals(Config.image_path)

    # 2. 提取 SAM3 区域
    sam3_boxes, sam3_scores = run_sam3_proposals(Config.image_path, Config.text_prompt)

    # 2.5 融合与最终全局去重
    merged_boxes, merged_scores = merge_and_deduplicate(yolo_boxes, yolo_scores, sam3_boxes, sam3_scores)

    # 3. 读取点云数据
    tree_points = CoordinateProcessor.read_las_folder(Config.las_path) if os.path.isdir(Config.las_path) \
        else CoordinateProcessor.read_las_file_with_clustering(Config.las_path)
    pixel_coords, _ = CoordinateProcessor.las_to_ortho_coords(tree_points, Config.ortho_path)
    points = CoordinateProcessor.scale_points(pixel_coords, Config.scale)

    W, H = Image.open(Config.image_path).size

    # 【修改】：传入完整的 YOLO、SAM3 以及 merged 候选框，确保点云能跨阶段召回最优框并排查冗余大框
    prompts = match_prompts_refined(
        points=points,
        merged_boxes=merged_boxes,
        merged_scores=merged_scores,
        fallback_size=Config.fallback_box_size,
        img_w=W,
        img_h=H,
        yolo_boxes=yolo_boxes,
        yolo_scores=yolo_scores,
        sam3_boxes=sam3_boxes,
        sam3_scores=sam3_scores
    )

    # 4. 执行分割
    final_mask = run_segmentation_v5(Config.image_path, prompts)
    cv2.imwrite(os.path.join(Config.output_dir, "final_merged_mask.png"), final_mask * 255)

    # 【新增】：提取 Phase 3 产出的包含 YOLO 原始置信度的边界框阵列
    phase3_boxes = np.array([p["box"] for p in prompts])
    phase3_scores = np.array([p["score"] for p in prompts])

    # 5. 评估并保存
    evaluate_and_visualize(
        pred_mask=final_mask,
        image_path=Config.image_path,
        gt_path=Config.gt_path,
        pred_boxes=phase3_boxes,  # 采用点云补偿后的完整框
        pred_scores=phase3_scores  # 采用继承了对应 YOLO 的置信度
    )
    print("\n[Done] YOLO(滑动) + SAM3(滑动) 并行检测融合 -> 点云补偿 -> SAM1(分割) 级联工作流全部完成！")


if __name__ == "__main__":
    main()