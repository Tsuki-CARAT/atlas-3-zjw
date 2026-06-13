import os
import time
import cv2
import numpy as np
import acl

def letterbox(img, size=640, fill=114):
    h, w = img.shape[:2]
    scale = min(size/w, size/h)
    new_w, new_h = int(w*scale), int(h*scale)
    img_resized = cv2.resize(img, (new_w, new_h))
    canvas = np.full((size, size, 3), fill, dtype=np.uint8)
    pad_x = (size - new_w) // 2
    pad_y = (size - new_h) // 2
    canvas[pad_y:pad_y+new_h, pad_x:pad_x+new_w] = img_resized
    return canvas, scale, pad_x, pad_y

def nms(boxes, scores, iou_thresh):
    indices = cv2.dnn.NMSBoxes(
        [[b[0],b[1],b[2]-b[0],b[3]-b[1]] for b in boxes],
        scores, 0.0, iou_thresh)
    return [int(i) for i in indices]

def postprocess(output, scale, pad_x, pad_y, conf_thresh=0.1, iou_thresh=0.45):
    pred = output
    boxes, scores = [], []
    for i in range(pred.shape[1]):
        conf = float(pred[4, i])
        if conf < conf_thresh:
            continue
        cx, cy = float(pred[0,i]), float(pred[1,i])
        w, h   = float(pred[2,i]), float(pred[3,i])
        x0 = max(0, int((cx - w/2 - pad_x) / scale))
        y0 = max(0, int((cy - h/2 - pad_y) / scale))
        x1 = int((cx + w/2 - pad_x) / scale)
        y1 = int((cy + h/2 - pad_y) / scale)
        boxes.append([x0,y0,x1,y1])
        scores.append(conf)
    if not boxes:
        return []
    kept = nms(boxes, scores, iou_thresh)
    return [{'box': boxes[i], 'score': scores[i]} for i in kept]

def infer(model_id, model_desc, img_nchw):
    input_dataset = acl.mdl.create_dataset()
    input_size = img_nchw.nbytes
    input_buf, _ = acl.rt.malloc(input_size, 0)
    input_ptr = acl.util.bytes_to_ptr(img_nchw.tobytes())
    acl.rt.memcpy(input_buf, input_size, input_ptr, input_size, 1)
    acl.mdl.add_dataset_buffer(input_dataset, acl.create_data_buffer(input_buf, input_size))

    output_dataset = acl.mdl.create_dataset()
    output_size = acl.mdl.get_output_size_by_index(model_desc, 0)
    output_buf, _ = acl.rt.malloc(output_size, 0)
    acl.mdl.add_dataset_buffer(output_dataset, acl.create_data_buffer(output_buf, output_size))

    acl.mdl.execute(model_id, input_dataset, output_dataset)

    out_buf = acl.get_data_buffer_addr(acl.mdl.get_dataset_buffer(output_dataset, 0))
    out_bytes = acl.util.ptr_to_bytes(out_buf, output_size)
    output = np.frombuffer(out_bytes, dtype=np.float32).reshape(5, 8400)

    acl.rt.free(input_buf)
    acl.rt.free(output_buf)
    return output

if __name__ == '__main__':
    acl.init()
    acl.rt.set_device(0)
    ctx, _ = acl.rt.create_context(0)

    model_id, _ = acl.mdl.load_from_file("../models/insulator.om")
    model_desc = acl.mdl.create_desc()
    acl.mdl.get_desc(model_desc, model_id)

    DATA_DIR = "../data/"
    OUT_DIR  = "../data/results/"
    os.makedirs(OUT_DIR, exist_ok=True)

    imgs = sorted([f for f in os.listdir(DATA_DIR) if f.endswith('.jpg') and 'output' not in f])
    print(f"共找到 {len(imgs)} 张图片，开始检测...\n")

    total, detected = 0, 0
    t_all = time.time()

    for fname in imgs:
        fpath = os.path.join(DATA_DIR, fname)
        img_bgr = cv2.imread(fpath)
        if img_bgr is None:
            continue
        img_h, img_w = img_bgr.shape[:2]
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        canvas, scale, pad_x, pad_y = letterbox(img_rgb)
        img_float = canvas.astype(np.float32) / 255.0
        img_nchw = np.ascontiguousarray(np.transpose(img_float, (2,0,1))[np.newaxis,:])

        t1 = time.time()
        output = infer(model_id, model_desc, img_nchw)
        fps = 1 / (time.time() - t1)

        dets = postprocess(output, scale, pad_x, pad_y)
        total += 1

        if dets:
            detected += 1
            for det in dets:
                x0,y0,x1,y1 = det['box']
                score = det['score']
                cv2.rectangle(img_bgr, (x0,y0), (x1,y1), (0,255,0), 3)
                cv2.putText(img_bgr, f"insulator {score:.2f}",
                           (x0, max(y0-8,20)),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
            print(f"[检测到] {fname}: {len(dets)}个目标  fps={fps:.1f}")
        else:
            print(f"[未检测] {fname}  fps={fps:.1f}")

        out_path = os.path.join(OUT_DIR, fname)
        cv2.imwrite(out_path, img_bgr)

    elapsed = time.time() - t_all
    print(f"\n完成！共 {total} 张，检测到目标 {detected} 张")
    print(f"总耗时 {elapsed:.1f}s，平均 {elapsed/total*1000:.1f}ms/张")

    acl.mdl.unload(model_id)
    acl.mdl.destroy_desc(model_desc)
    acl.rt.destroy_context(ctx)
    acl.rt.reset_device(0)
    acl.finalize()
