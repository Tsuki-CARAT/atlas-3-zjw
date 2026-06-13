import os, time, base64, glob, json, random, threading
from http.server import HTTPServer, BaseHTTPRequestHandler
import cv2
import numpy as np
import acl

# ── ACL 初始化 ──
acl.init()
acl.rt.set_device(0)
ctx, _ = acl.rt.create_context(0)
model_id, _ = acl.mdl.load_from_file("./models/insulator.om")
model_desc = acl.mdl.create_desc()
acl.mdl.get_desc(model_desc, model_id)
print("模型加载完成")

# ── 全局状态 ──
camera_lock    = threading.Lock()
latest_result  = None
latest_info    = {'fps': 0, 'count': 0, 'time': '—'}
camera_running = False
camera_thread  = None
g_thresh       = 0.45

# ── letterbox ──
def letterbox(img, size=640):
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        return np.full((size, size, 3), 114, dtype=np.uint8), 1.0, 0, 0
    scale = min(size / w, size / h)
    nw = max(1, int(w * scale))
    nh = max(1, int(h * scale))
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    px = (size - nw) // 2
    py = (size - nh) // 2
    canvas[py:py+nh, px:px+nw] = cv2.resize(img, (nw, nh))
    return canvas, scale, px, py

# ── NPU推理 ──
def infer(inp):
    ds = acl.mdl.create_dataset()
    sz = inp.nbytes
    buf, _ = acl.rt.malloc(sz, 0)
    acl.rt.memcpy(buf, sz, acl.util.bytes_to_ptr(inp.tobytes()), sz, 1)
    acl.mdl.add_dataset_buffer(ds, acl.create_data_buffer(buf, sz))
    od  = acl.mdl.create_dataset()
    osz = acl.mdl.get_output_size_by_index(model_desc, 0)
    ob, _ = acl.rt.malloc(osz, 0)
    acl.mdl.add_dataset_buffer(od, acl.create_data_buffer(ob, osz))
    acl.mdl.execute(model_id, ds, od)
    ptr = acl.get_data_buffer_addr(acl.mdl.get_dataset_buffer(od, 0))
    out = np.frombuffer(acl.util.ptr_to_bytes(ptr, osz),
                        dtype=np.float32).reshape(5, 8400).copy()
    acl.rt.free(buf)
    acl.rt.free(ob)
    return out

# ── NMS（兼容 OpenCV 4.x 返回二维索引）──
def safe_nms(boxes_xywh, scores, score_thresh=0.0, nms_thresh=0.45):
    idx = cv2.dnn.NMSBoxes(boxes_xywh, scores, score_thresh, nms_thresh)
    if idx is None or len(idx) == 0:
        return []
    idx = np.array(idx).flatten().tolist()
    return [int(i) for i in idx]

# ── 后处理 ──
def postprocess(output, scale, px, py, thresh=0.25):
    # output 已经是 640x640 下的绝对坐标，需还原到原图
    boxes, scores = [], []
    for i in range(output.shape[1]):
        conf = float(output[4, i])
        if not np.isfinite(conf) or conf < thresh:
            continue
        cx = float(output[0, i]); cy = float(output[1, i])
        bw = float(output[2, i]); bh = float(output[3, i])
        if not (np.isfinite(cx) and np.isfinite(cy) and
                np.isfinite(bw) and np.isfinite(bh)):
            continue
        # 从 640x640 letterbox 坐标还原到原图坐标
        x0 = int((cx - bw/2 - px) / scale)
        y0 = int((cy - bh/2 - py) / scale)
        x1 = int((cx + bw/2 - px) / scale)
        y1 = int((cy + bh/2 - py) / scale)
        # 过滤无效框
        if x1 <= x0 or y1 <= y0:
            continue
        if (x1 - x0) < 5 or (y1 - y0) < 5:
            continue
        boxes.append([x0, y0, x1, y1])
        scores.append(conf)
    if not boxes:
        return []
    # 用原图坐标做 NMS
    boxes_xywh = [[b[0], b[1], b[2]-b[0], b[3]-b[1]] for b in boxes]
    kept = safe_nms(boxes_xywh, scores)
    return [{'box': boxes[i], 'score': scores[i]} for i in kept]

# ── 画框 ──
def draw_boxes(img_bgr, dets, small=False):
    result = img_bgr.copy()
    H, W   = result.shape[:2]
    lw = 2 if small else 3
    fs = 0.55 if small else 0.7
    for det in dets:
        try:
            raw = det['box']
            x0 = max(0,   int(raw[0]))
            y0 = max(0,   int(raw[1]))
            x1 = min(W-1, int(raw[2]))
            y1 = min(H-1, int(raw[3]))
            if x1 <= x0 or y1 <= y0:
                continue
            score = float(det['score'])
            cv2.rectangle(result, (x0, y0), (x1, y1), (0, 255, 80), lw)
            label = f"insulator {score:.2f}"
            (tw, th), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
            by0 = max(th + 8, y0)
            cv2.rectangle(result,
                          (x0, by0-th-8), (x0+tw+6, by0),
                          (0, 255, 80), -1)
            cv2.putText(result, label, (x0+3, by0-4),
                        cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 2)
        except Exception as e:
            print("draw_boxes 跳过一个框:", e)
    return result

# ── 单次检测 ──
def run_detect(img_bgr, thresh=0.25):
    rgb    = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    canvas, scale, px, py = letterbox(rgb)
    inp = np.ascontiguousarray(
        np.transpose(canvas.astype(np.float32) / 255.0, (2, 0, 1))[None])
    t0   = time.time()
    out  = infer(inp)
    fps  = round(1.0 / (time.time() - t0), 1)
    dets = postprocess(out, scale, px, py, thresh)
    return fps, dets

# ── 摄像头推流线程 ──
def camera_loop():
    global latest_result, latest_info, camera_running
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    print(f"摄像头: {cap.get(3):.0f}x{cap.get(4):.0f}")

    while camera_running:
        ret, frame = cap.read()
        if not ret or frame is None or frame.size == 0:
            time.sleep(0.05)
            continue
        try:
            h, w = frame.shape[:2]
            if h < 10 or w < 10:
                continue
            frame = np.ascontiguousarray(frame)
            fps, dets = run_detect(frame, g_thresh)
            drawn = draw_boxes(frame, dets, small=True)
            cv2.putText(drawn, f"FPS:{fps}",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 80), 2)
            cv2.putText(drawn, f"OBJ:{len(dets)}",
                        (10, 56), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 200, 255), 2)
            _, buf = cv2.imencode('.jpg', drawn,
                                  [cv2.IMWRITE_JPEG_QUALITY, 75])
            with camera_lock:
                latest_result = buf.tobytes()
                latest_info   = {
                    'fps': fps, 'count': len(dets),
                    'time': time.strftime('%H:%M:%S')
                }
        except Exception as e:
            import traceback
            print("推理错误:", e)
            traceback.print_exc()

    cap.release()
    print("摄像头已关闭")

# ── multipart 解析 ──
def parse_multipart(rfile, content_type, content_length):
    boundary = None
    for part in content_type.split(';'):
        p = part.strip()
        if p.startswith('boundary='):
            boundary = p[9:].strip().encode()
            break
    if not boundary:
        return []
    raw     = rfile.read(content_length)
    results = []
    for part in raw.split(b'--' + boundary):
        if b'name="image' in part and b'\r\n\r\n' in part:
            header, data = part.split(b'\r\n\r\n', 1)
            data  = data.rstrip(b'\r\n--')
            fname = 'image.jpg'
            if b'filename="' in header:
                try:
                    fname = (header.split(b'filename="')[1]
                             .split(b'"')[0]
                             .decode('utf-8', 'replace'))
                except Exception:
                    pass
            results.append((fname, data))
    return results

# ── HTTP Handler ──
class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header('Access-Control-Allow-Origin',  '*')
        self.send_header('Access-Control-Allow-Methods', 'GET,POST,OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()

    def qp(self):
        d = {}
        if '?' in self.path:
            for kv in self.path.split('?')[1].split('&'):
                if '=' in kv:
                    k, v = kv.split('=', 1)
                    d[k] = v
        return d

    def do_GET(self):
        global camera_running, camera_thread, g_thresh
        path = self.path.split('?')[0]
        p    = self.qp()

        if path == '/':
            with open('./monitor.html', 'rb') as f:
                content = f.read()
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', len(content))
            self.end_headers()
            self.wfile.write(content)

        elif path == '/stream':
            self.send_response(200)
            self.send_header('Content-Type',
                             'multipart/x-mixed-replace; boundary=frame')
            self.send_header('Cache-Control', 'no-cache')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            try:
                while True:
                    with camera_lock:
                        frame = latest_result
                    if frame:
                        self.wfile.write(b'--frame\r\n'
                                         b'Content-Type: image/jpeg\r\n\r\n')
                        self.wfile.write(frame)
                        self.wfile.write(b'\r\n')
                    else:
                        time.sleep(0.05)
                    time.sleep(0.04)
            except Exception:
                pass

        elif path == '/camera/start':
            thresh   = float(p.get('thresh', 0.25))
            g_thresh = thresh
            if not camera_running:
                camera_running = True
                camera_thread  = threading.Thread(
                    target=camera_loop, daemon=True)
                camera_thread.start()
                self._json({'status': 'started'})
            else:
                self._json({'status': 'already running'})

        elif path == '/camera/stop':
            camera_running = False
            import time as _t; _t.sleep(0.5)
            self._json({'status': 'stopped'})

        elif path == '/camera/info':
            with camera_lock:
                info = dict(latest_info)
            info['running'] = camera_running
            self._json(info)

        elif path == '/camera/thresh':
            g_thresh = float(p.get('v', 0.25))
            self._json({'thresh': g_thresh})

        elif path == '/detect_sample':
            thresh = float(p.get('thresh', 0.25))
            files  = [f for f in glob.glob('./data/*.jpg')
                      if 'output' not in f]
            if not files:
                self._json({'error': 'no images'}, 404)
                return
            fpath = random.choice(files)
            img   = cv2.imread(fpath)
            fps, dets = run_detect(img, thresh)
            drawn = draw_boxes(img, dets)
            _, buf = cv2.imencode('.jpg', drawn,
                                  [cv2.IMWRITE_JPEG_QUALITY, 88])
            self._json({
                'img':        'data:image/jpeg;base64,' +
                              base64.b64encode(buf).decode(),
                'count':      len(dets),
                'fps':        fps,
                'filename':   os.path.basename(fpath),
                'detections': [{'score': round(d['score'], 4),
                                'box':   d['box']} for d in dets],
            })

        else:
            self._json({'error': 'not found'}, 404)

    def do_POST(self):
        path = self.path.split('?')[0]
        p    = self.qp()

        if path == '/detect':
            try:
                thresh = float(p.get('thresh', 0.25))
                ct = self.headers.get('Content-Type', '')
                cl = int(self.headers.get('Content-Length', 0))
                files = parse_multipart(self.rfile, ct, cl)
                if not files:
                    self._json({'error': 'no image'})
                    return
                _, img_data = files[0]
                arr = np.frombuffer(img_data, np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is None:
                    self._json({'error': 'decode failed'})
                    return
                fps, dets = run_detect(img, thresh)
                drawn = draw_boxes(img, dets)
                _, buf = cv2.imencode('.jpg', drawn,
                                      [cv2.IMWRITE_JPEG_QUALITY, 88])
                self._json({
                    'img':        'data:image/jpeg;base64,' +
                                  base64.b64encode(buf).decode(),
                    'count':      len(dets),
                    'fps':        fps,
                    'detections': [{'score': round(d['score'], 4),
                                    'box':   d['box']} for d in dets],
                })
            except Exception as e:
                import traceback
                traceback.print_exc()
                self._json({'error': str(e)}, 500)
        else:
            self._json({'error': 'not found'}, 404)

    def _json(self, data, code=200):
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header('Content-Type',   'application/json')
        self.send_header('Content-Length', len(body))
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(body)

if __name__ == '__main__':
    server = HTTPServer(('0.0.0.0', 5000), Handler)
    print("服务已启动: http://192.168.0.2:5000")
    server.serve_forever()
