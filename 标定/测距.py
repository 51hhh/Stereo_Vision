import cv2
import numpy as np
import time

# ================= 配置区域 =================
CHECKERBOARD = (9, 6) 
CAM_L_ID = 2
CAM_R_ID = 0
WIDTH = 1920
HEIGHT = 1200
CALIB_FILE = "stereo_params.npz"
# ===========================================

def load_stereo_params(filepath):
    try:
        data = np.load(filepath)
        return data
    except IOError:
        print(f"❌ 错误：无法加载 {filepath}")
        exit()

def main():
    # 0. 检查 CUDA 是否可用
    if cv2.cuda.getCudaEnabledDeviceCount() == 0:
        print("❌ 错误：未检测到 CUDA 设备！请检查 OpenCV 是否编译了 CUDA 支持。")
        print("   (Jetson JetPack 默认自带 CUDA OpenCV，请确认环境)")
        exit()
    else:
        print(f"✅ 检测到 CUDA 设备: {cv2.cuda.getCudaEnabledDeviceCount()} 个")
        cv2.cuda.printCudaDeviceInfo(0)

    # 1. 加载标定数据
    print(f"\n正在加载标定参数: {CALIB_FILE} ...")
    params = load_stereo_params(CALIB_FILE)
    
    M1, d1 = params["M1"], params["d1"]
    M2, d2 = params["M2"], params["d2"]
    R1, P1 = params["R1"], params["P1"]
    R2, P2 = params["R2"], params["P2"]
    T = params["T"]
    
    focal_length_x = P2[0, 0]
    baseline = abs(T[0][0])
    
    print(f"焦距 (fx): {focal_length_x:.2f} px")
    print(f"基线 (B) : {baseline:.4f} m")

    # 2. 初始化相机 (MJPG 模式)
    cap_l = cv2.VideoCapture(CAM_L_ID, cv2.CAP_V4L2)
    cap_r = cv2.VideoCapture(CAM_R_ID, cv2.CAP_V4L2)

    for cap in [cap_l, cap_r]:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

    if not cap_l.isOpened() or not cap_r.isOpened():
        print("❌ 无法打开相机！")
        return

    # 3. 准备 GPU 资源 (一次性操作)
    print("\n正在分配 GPU 内存并上传映射表...")
    
    # 生成映射表 (CPU 计算一次)
    # 注意：为了 GPU 性能和精度，我们使用 CV_32FC1 (浮点数)
    map1_l_cpu, map2_l_cpu = cv2.initUndistortRectifyMap(
        M1, d1, R1, P1, (WIDTH, HEIGHT), cv2.CV_32FC1)
    map1_r_cpu, map2_r_cpu = cv2.initUndistortRectifyMap(
        M2, d2, R2, P2, (WIDTH, HEIGHT), cv2.CV_32FC1)

    # 创建 GPU 上的映射表容器
    gpu_map1_l = cv2.cuda_GpuMat()
    gpu_map2_l = cv2.cuda_GpuMat()
    gpu_map1_r = cv2.cuda_GpuMat()
    gpu_map2_r = cv2.cuda_GpuMat()

    # 将映射表上传到 GPU (Upload)
    gpu_map1_l.upload(map1_l_cpu)
    gpu_map2_l.upload(map2_l_cpu)
    gpu_map1_r.upload(map1_r_cpu)
    gpu_map2_r.upload(map2_r_cpu)

    # 创建用于存放图像的 GPU 容器
    gpu_frame_l = cv2.cuda_GpuMat()
    gpu_frame_r = cv2.cuda_GpuMat()
    gpu_rect_l = cv2.cuda_GpuMat() # 存放矫正后的左图
    gpu_rect_r = cv2.cuda_GpuMat() # 存放矫正后的右图
    gpu_gray_l = cv2.cuda_GpuMat()
    gpu_gray_r = cv2.cuda_GpuMat()

    print("\n=== 开始 GPU 加速测量 (按 'q' 退出) ===")
    
    prev_time = time.time()
    
    while True:
        ret_l, frame_l = cap_l.read()
        ret_r, frame_r = cap_r.read()

        if not ret_l or not ret_r:
            break

        # ================= GPU 处理流水线 =================
        
        # 1. Upload: 将原始图像从 CPU 内存传送到 GPU 显存
        gpu_frame_l.upload(frame_l)
        gpu_frame_r.upload(frame_r)

        # 2. Remap: 在 GPU 上进行畸变矫正 (极快)
        # 使用线性插值 (INTER_LINEAR)
        gpu_rect_l = cv2.cuda.remap(gpu_frame_l, gpu_map1_l, gpu_map2_l, 
                                    interpolation=cv2.INTER_LINEAR)
        gpu_rect_r = cv2.cuda.remap(gpu_frame_r, gpu_map1_r, gpu_map2_r, 
                                    interpolation=cv2.INTER_LINEAR)

        # 3. Download: 将矫正后的图像下载回 CPU (为了找角点和显示)
        # 注意：findChessboardCorners 必须在 CPU 上跑
        rect_l = gpu_rect_l.download()
        rect_r = gpu_rect_r.download()

        # 转灰度 (虽然可以用 GPU 转，但传回 CPU 是 BGR，OpenCV CPU 版找角点需要灰度)
        # 为了极致优化，我们也可以在 GPU 转灰度再下载，但这里为了画图方便保留 BGR 下载
        gray_l = cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY)
        
        # ================= CPU 计算部分 =================

        # 4. 寻找棋盘格 (CPU 瓶颈，无法避免，但分辨率高时精度高)
        # flags=cv2.CALIB_CB_FAST_CHECK 可以加速检测，但在高分辨率下可能会牺牲一点稳定性
        found_l, corners_l = cv2.findChessboardCorners(gray_l, CHECKERBOARD, 
                                                       cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK)
        found_r, corners_r = cv2.findChessboardCorners(gray_r, CHECKERBOARD, 
                                                       cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK)

        if found_l and found_r:
            # 亚像素优化
            term = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners_l = cv2.cornerSubPix(gray_l, corners_l, (11, 11), (-1, -1), term)
            corners_r = cv2.cornerSubPix(gray_r, corners_r, (11, 11), (-1, -1), term)

            center_idx = (CHECKERBOARD[0] * CHECKERBOARD[1]) // 2
            pt_l = corners_l[center_idx][0]
            pt_r = corners_r[center_idx][0]

            disparity = pt_l[0] - pt_r[0]

            if disparity > 1.0: 
                distance_m = (focal_length_x * baseline) / disparity
                distance_mm = distance_m * 1000

                # 绘图
                cv2.drawChessboardCorners(rect_l, CHECKERBOARD, corners_l, True)
                cv2.drawChessboardCorners(rect_r, CHECKERBOARD, corners_r, True)
                
                info = f"Dist: {distance_mm:.1f}mm ({distance_m:.3f}m)"
                cv2.putText(rect_l, info, (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                print(f"测距: {distance_m:.4f}m (FPS: {1.0/(time.time()-prev_time):.1f})")

        # 计算 FPS
        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time)
        prev_time = curr_time
        
        # 显示 FPS
        cv2.putText(rect_l, f"FPS: {fps:.1f}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        # 显示缩小后的图
        vis = np.hstack((rect_l, rect_r))
        vis_small = cv2.resize(vis, None, fx=0.5, fy=0.5)
        cv2.imshow("Stereo (GPU Accelerated)", vis_small)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap_l.release()
    cap_r.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()