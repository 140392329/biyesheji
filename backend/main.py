import os
import cv2
import torch
import numpy as np
import base64
import math
import shutil
import tempfile
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from utils.model import CSRNet

# ================= 配置与模型加载 =================
@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield

app = FastAPI(title="人群计数 API", lifespan=lifespan)

# 跨域配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 静态文件挂载（绝对路径，避免找不到文件）
BASE_DIR = os.path.dirname(__file__)
TEMP_DIR = os.path.join(BASE_DIR, "temp")
CKPT_PATH = os.path.join(BASE_DIR, "ckpts/PartAmodel_best.pth.tar")
os.makedirs(TEMP_DIR, exist_ok=True)
app.mount("/temp", StaticFiles(directory=TEMP_DIR), name="temp")

# 设备与模型初始化
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = None

def load_model():
    """加载CSRNet模型"""
    global model
    if not os.path.exists(CKPT_PATH):
        raise FileNotFoundError(f"模型权重不存在: {CKPT_PATH}")
    ckpt = torch.load(CKPT_PATH, map_location=device)
    model = CSRNet(training=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    print(f"[INFO] 模型加载完成，使用设备: {device}")




# # ================= 图像处理工具函数 =================


def preprocess_image(img_cv2):
    """预处理：归一化到[-1,1]，resize 到 1024x768"""
    img = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (1024, 768))
    img = img.astype(np.float32) / 255.0
    img = (img - 0.5) / 0.5
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, axis=0)
    return torch.tensor(img, dtype=torch.float32)

def get_density_map_visualization(density_map):
    """密度图转base64，用于图片推理"""
    dm = density_map.copy()
    if dm.max() > 0:
        dm = dm / dm.max()
    dm = (dm * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(dm, cv2.COLORMAP_JET)
    heatmap = cv2.resize(heatmap, (512, 384))
    _, buffer = cv2.imencode('.jpg', heatmap)
    return base64.b64encode(buffer).decode('utf-8')

def imread_unicode(path):
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)

def imwrite_unicode(path, img):
    ext = os.path.splitext(path)[1] or ".jpg"
    ok, buffer = cv2.imencode(ext, img)
    if not ok:
        return False
    buffer.tofile(path)
    return True

# ================= 视频合成函数 =================
def generate_density_video(frames_dir, output_video_path, fps=30):
    """合成浏览器兼容的H.264编码视频"""
    images = [img for img in os.listdir(frames_dir) if img.lower().endswith((".jpg", ".jpeg", ".png"))]
    if not images:
        print(f"[WARN] 目录 {frames_dir} 无有效图片")
        return False
    
    # 按帧序号排序，防止画面错乱
    images.sort(key=lambda x: int(x.split('_')[1].split('.')[0]))
    
    # 读取第一帧获取视频宽高
    first_frame = imread_unicode(os.path.join(frames_dir, images[0]))
    if first_frame is None:
        print(f"[ERROR] 无法读取帧图片，视频合成失败")
        return False
    height, width = first_frame.shape[:2]
    
    # 优先使用H.264编码，浏览器原生支持
    fourcc_list = [
        cv2.VideoWriter_fourcc(*'avc1'),
        cv2.VideoWriter_fourcc(*'mp4v'),
        cv2.VideoWriter_fourcc(*'MJPG')
    ]
    
    tmp_video_path = os.path.join(tempfile.gettempdir(), f"crowd_density_{os.urandom(8).hex()}.mp4")
    video_writer = None
    for fourcc in fourcc_list:
        video_writer = cv2.VideoWriter(tmp_video_path, fourcc, fps, (width, height), isColor=True)
        if video_writer.isOpened():
            print(f"[INFO] 使用编码器: {fourcc.to_bytes(4, byteorder='little').decode()}")
            break
        video_writer.release()
    
    if not video_writer or not video_writer.isOpened():
        print(f"[ERROR] 所有编码器均初始化失败")
        return False

    # 逐帧写入视频
    write_count = 0
    for img_name in images:
        img_path = os.path.join(frames_dir, img_name)
        img = imread_unicode(img_path)
        if img is None:
            continue
        img = cv2.resize(img, (width, height))
        video_writer.write(img)
        write_count += 1
    
    video_writer.release()
    if write_count > 0 and os.path.exists(tmp_video_path):
        shutil.move(tmp_video_path, output_video_path)
    else:
        try:
            os.remove(tmp_video_path)
        except OSError:
            pass
    print(f"[INFO] 视频合成完成，共写入{write_count}帧，保存路径：{output_video_path}")
    return write_count > 0 and os.path.exists(output_video_path)

# ================= API 端点（和前端完全匹配） =================
@app.post("/predict/image")
async def predict_image(file: UploadFile = File(...)):
    """图片推理接口，固定最优参数"""
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        return JSONResponse(status_code=400, content={"message": "无法读取图片文件"})
    
    # 预处理+推理
    img_tensor = preprocess_image(img).to(device)
    with torch.no_grad():
        output = model(img_tensor)
        count = max(0, output.sum().item())
        density_map = output.squeeze().cpu().numpy()
    
    # 生成密度图
    heatmap_b64 = get_density_map_visualization(density_map)
    return {"count": math.ceil(count), "heatmap": heatmap_b64}

@app.post("/predict/video")
async def predict_video(file: UploadFile = File(...), frame_skip: int = Form(5)):
    """视频推理接口，仅保留抽帧参数"""
    # 1. 初始化会话目录
    session_id = os.urandom(8).hex()
    work_dir = os.path.join(TEMP_DIR, session_id)
    density_frames_dir = os.path.join(work_dir, "density_imgs")
    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(density_frames_dir, exist_ok=True)

    # 2. 保存原视频
    original_filename = file.filename
    original_video_path = os.path.join(work_dir, original_filename)
    with open(original_video_path, "wb") as f:
        f.write(await file.read())

    # 3. 读取原视频信息
    cap = cv2.VideoCapture(original_video_path)
    if not cap.isOpened():
        return JSONResponse(status_code=400, content={"message": "无法打开视频文件"})
    
    original_fps = cap.get(cv2.CAP_PROP_FPS)
    counts = []
    frame_idx = 0
    saved_idx = 0

    print(f"[INFO] 视频推理：抽帧间隔={frame_skip}, 原视频FPS={original_fps}")

    # 4. 逐帧推理+保存密度图
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        if frame_idx % frame_skip == 0:
            # 预处理+推理
            img_tensor = preprocess_image(frame).to(device)
            with torch.no_grad():
                output = model(img_tensor)
                cnt = max(0, output.sum().item())
                dm = output.squeeze().cpu().numpy()
            
            counts.append(math.ceil(cnt))

            # 生成热力图并保存
            dm_vis = dm.copy()
            if dm_vis.max() > 0:
                dm_vis = dm_vis / dm_vis.max()
            dm_vis = (dm_vis * 255).astype(np.uint8)
            heatmap = cv2.applyColorMap(dm_vis, cv2.COLORMAP_JET)
            heatmap = cv2.resize(heatmap, (frame.shape[1], frame.shape[0]))
            
            save_path = os.path.join(density_frames_dir, f"frame_{saved_idx:05d}.jpg")
            if imwrite_unicode(save_path, heatmap):
                saved_idx += 1
            else:
                print(f"[WARN] density image save failed: {save_path}")

        frame_idx += 1
    
    cap.release()

    if len(counts) == 0:
        return JSONResponse(status_code=400, content={"message": "视频无有效帧可处理"})

    # 5. 合成密度图视频
    density_video_filename = f"density_{os.path.splitext(original_filename)[0]}.mp4"
    density_video_path = os.path.join(work_dir, density_video_filename)
    
    out_fps = max(1, original_fps / frame_skip)
    video_success = generate_density_video(density_frames_dir, density_video_path, fps=out_fps)
    
    if not video_success:
        return JSONResponse(status_code=500, content={"message": "密度图视频合成失败"})

    # 6. 返回结果
    API_BASE_URL = "http://localhost:8000"
    return {
        "counts": counts,
        "max_count": max(counts),
        "avg_count": math.ceil(float(np.mean(counts))),
        "original_video_url": f"{API_BASE_URL}/temp/{session_id}/{original_filename}",
        "density_video_url": f"{API_BASE_URL}/temp/{session_id}/{density_video_filename}"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
