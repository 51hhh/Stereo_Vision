import cv2
import numpy as np
import glob
import os

# ================= 配置区域 =================
# 务必确认这里的角点数是对的！！
CHECKERBOARD = (9, 6) 
# 务必确认方块大小是对的 (米)！！
SQUARE_SIZE = 0.024

IMG_DIR_L = "calib_data/left/*.jpg"
IMG_DIR_R = "calib_data/right/*.jpg"
# ===========================================

# 准备 3D 坐标点
objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
objp = objp * SQUARE_SIZE

objpoints = [] 
imgpoints_l = [] 
imgpoints_r = [] 

images_l = sorted(glob.glob(IMG_DIR_L))
images_r = sorted(glob.glob(IMG_DIR_R))

print(f"找到图片对: {len(images_l)} 对")
img_shape = None

# 1. 提取角点
for img_l_path, img_r_path in zip(images_l, images_r):
    img_l = cv2.imread(img_l_path)
    img_r = cv2.imread(img_r_path)
    if img_shape is None:
        img_shape = img_l.shape[:2][::-1]

    gray_l = cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)

    ret_l, corners_l = cv2.findChessboardCorners(gray_l, CHECKERBOARD, None)
    ret_r, corners_r = cv2.findChessboardCorners(gray_r, CHECKERBOARD, None)

    if ret_l and ret_r:
        # 亚像素优化 (关键步骤！能把精度从 1px 提升到 0.1px)
        criteria_subpix = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners_l = cv2.cornerSubPix(gray_l, corners_l, (11, 11), (-1, -1), criteria_subpix)
        corners_r = cv2.cornerSubPix(gray_r, corners_r, (11, 11), (-1, -1), criteria_subpix)

        objpoints.append(objp)
        imgpoints_l.append(corners_l)
        imgpoints_r.append(corners_r)
    else:
        print(f"跳过无法识别的图片: {os.path.basename(img_l_path)}")

# 2. 单独标定 (Separate Calibration)
print("\n--- 步骤 1: 单独标定左相机 ---")
ret_l, mtx_l, dist_l, rvecs_l, tvecs_l = cv2.calibrateCamera(
    objpoints, imgpoints_l, img_shape, None, None)
print(f"左相机 RMS: {ret_l:.4f} (目标 < 0.5)")

print("\n--- 步骤 2: 单独标定右相机 ---")
ret_r, mtx_r, dist_r, rvecs_r, tvecs_r = cv2.calibrateCamera(
    objpoints, imgpoints_r, img_shape, None, None)
print(f"右相机 RMS: {ret_r:.4f} (目标 < 0.5)")

# 如果单目 RMS 依然很大(>1.0)，说明图片质量差，不要继续算双目了
if ret_l > 1.0 or ret_r > 1.0:
    print("\n❌ 单目标定失败！图片模糊或角点提取不准，请重拍。")
    exit()

# 3. 双目标定 (Stereo Calibration)
print("\n--- 步骤 3: 联合双目标定 (固定内参) ---")
# 关键 Flag: CALIB_FIX_INTRINSIC
# 意思就是：用上面算好的 mtx 和 dist，不要乱改，只算 T 和 R
flags = cv2.CALIB_FIX_INTRINSIC

criteria_stereo = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5)

ret_stereo, M1, d1, M2, d2, R, T, E, F = cv2.stereoCalibrate(
    objpoints, imgpoints_l, imgpoints_r, 
    mtx_l, dist_l, 
    mtx_r, dist_r, 
    img_shape, criteria=criteria_stereo, flags=flags)

print(f"双目 RMS: {ret_stereo:.4f}")
print(f"平移向量 T:\n{T}")

# 4. 导出参数
R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
    M1, d1, M2, d2, img_shape, R, T, alpha=0)

np.savez("stereo_params.npz", 
         M1=M1, d1=d1, M2=M2, d2=d2, 
         R=R, T=T, R1=R1, R2=R2, P1=P1, P2=P2, Q=Q)
print("\n参数已保存。")