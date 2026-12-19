import numpy as np

def iou(box_a, box_b):
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])

    inter_w = max(0.0, min(box_a[2], box_b[2]) - max(box_a[0], box_b[0]))
    inter_h = max(0.0, min(box_a[3], box_b[3]) - max(box_a[1], box_b[1]))
    area_isec = inter_w * inter_h

    union = area_a + area_b - area_isec
    return area_isec / (union + 1e-8)

def mean_average_precision(preds, gts, iou_thresh=0.5):
    mAP = 0
    classes = list(set(p[0] for p in preds) | set(g[0] for g in gts))

    for cls in classes:
        cls_preds = sorted([p for p in preds if p[0] == cls], key=lambda x:x[1], reverse=True)
        cls_gts   = [g for g in gts   if g[0] == cls]

        TP = 0
        FP = 0

        Ps = []
        Rs = []

        for _, _, pbox in cls_preds:
            best_idx = None
            best_iou = 0

            for i, (_, gbox) in enumerate(cls_gts):
                cur_iou = iou(pbox, gbox)
                if cur_iou > iou_thresh and cur_iou > best_iou:
                    best_iou = cur_iou
                    best_idx = i

            if best_iou > 0:
                cls_gts.pop(best_idx)
                TP += 1
            else:
                FP += 1

            FN = len(cls_gts)
            P = TP / (TP + FP)
            R = TP / (TP + FN)

            Ps.append(P)
            Rs.append(R)

        mrec = np.concatenate(([0.0], Rs, [1.0]))
        mpre = np.concatenate(([1.0], Ps, [0.0]))

        for i in range(len(mpre) - 1, 0, -1):
            mpre[i - 1] = max(mpre[i - 1], mpre[i])

        idx = np.where(mrec[1:] != mrec[:-1])[0]
        ap = np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])

        mAP += ap
    
    mAP = mAP / len(classes)
    return mAP