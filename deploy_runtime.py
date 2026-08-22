"""
deploy_runtime.py

车载实时部署: 图像 + 指令 → OpenVLA → EE delta → IK → Robstride CAN → EL-A3 机械臂。

三线程结构: 
    camera_thread    —— RealSense D430 + 末端 USB 相机, 30Hz 采彩色帧, 水平拼接后写入 LatestFrame
    inference_thread —— 异步跑 OpenVLA, 写入 LatestAction
    control_thread   —— 固定 30Hz 控制环, 从最新 action 生成 waypoint, IK, CAN 下发

action 约定 (和训练数据必须一致):
    action = [dx, dy, dz, droll, dpitch, dyaw, gripper]
        前 3 维: 末端位置增量 (米)
        中 3 维: 末端姿态增量 (rad, 欧拉角顺序由训练数据决定)
        第 7 维: 夹爪目标 (绝对, 0 = 开, 1 = 合)
    DT_INF_EFFECTIVE: 训练数据两帧之间的时间间隔 (秒), 不是实际推理延迟

图像约定 (和训练数据必须一致):
    - 两路相机: RealSense (主视角) + 末端 USB (腕视角), 各 640x480
    - 各自独立 resize 到 224x224, 再各缩半宽成 112x224, 水平拼接为 224x224
    - 和训练时 _maybe_concat_images() 流程完全一致 (先各自 resize 再拼, 避免拉伸变形)

硬件:
    机械臂 : EL-A3 (6 个 Robstride rs-00, 1 CAN 总线)
    相机   : Intel RealSense D430 (pyrealsense2) + 末端 UVC USB 相机 (opencv-python)
    夹爪   : 第 7 个 Robstride 通道 (可换, 见 RobstrideGripper)

典型用法:
    sudo ip link set can0 up type can bitrate 1000000
    python deploy_runtime.py \
        --model_path /path/to/openvla_finetuned \
        --instruction "pick up the red cup" \
        --unnorm_key ela3_dataset \
        --can_channel can0 \
        --urdf_path ./EL-A3/EL-A3.urdf \
        --usb_device 0     # /dev/video0; 用 v4l2-ctl --list-devices 确认末端相机
"""

import argparse
import dataclasses
import math
import threading
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# 0. 常量: 部署前务必按实际情况调整
# ---------------------------------------------------------------------------
CAMERA_HZ            = 30
CONTROL_HZ           = 30
DT_CTRL              = 1.0 / CONTROL_HZ

# 训练数据采样周期 (秒). 数据采集 teleop_record.py 默认 hz=5.0, 即 0.2s.
# 如果你采集时改了 --hz 参数, 这里也要对应改.
DT_INF_EFFECTIVE     = 0.2

# 单控制周期安全上限 (防模型飞出去)
MAX_STEP_M           = 0.01        # 平移 1cm / tick
MAX_STEP_RAD         = 0.05        # 旋转 ~2.8° / tick

# 单次 VLA action 的合理上界 (防抽风). 训练数据 delta 通常 <3cm/<0.3rad per frame,
# 给 5 倍裕量足够; 超过就当野值, 落到 clip 里不入轨.
ACTION_MAX_DXYZ      = 0.15        # 米
ACTION_MAX_DRPY      = 0.60        # 弧度

# Temporal Ensemble: 用指数移动平均平滑 action, 防止模型从"静止"突变到"大动作".
ACTION_EMA_ALPHA     = 0.6         # 新 action 权重 (0~1, 越大越跟随新 action)

# 卡住检测 + 自动微扰: 训练数据开头有静止帧, 模型学到了"静止画面→零动作"的模式,
# 部署时会锁死在零. 当连续 N 步输出都低于阈值, 叠加一个小的探索性位移, 打破死循环.
STUCK_THRESHOLD_DXYZ = 0.0005      # 米, 低于此视为"模型在输出零"
STUCK_WINDOW         = 8           # 连续多少步低于阈值触发微扰
NUDGE_MAGNITUDE_XYZ  = 0.008      # 微扰位移幅度 (米), 约训练数据 action std 的 1/3
NUDGE_MAGNITUDE_RPY  = 0.02       # 微扰姿态幅度 (rad)

# 夹爪阈值 (绝对目标 > 阈值 → 合)
GRIPPER_CLOSE_TH     = 0.5

# 欧拉角顺序, 必须和训练数据一致 (数据采集用的是 ZYX: Rz @ Ry @ Rx)
EULER_ORDER          = "zyx"

# 相机原始图像尺寸
CAM_WIDTH            = 640
CAM_HEIGHT           = 480
# 训练时 RLDS pipeline 把每路相机图各自 resize 到 (224, 224), 再各缩半宽 (112, 224) 水平拼接为
# (224, 224) 输出. 部署端 DualCamera 必须完全复现此流程.
VLA_IMG_SIZE         = 224


# ---------------------------------------------------------------------------
# 1. 数据结构
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class EEPose:
    """末端位姿. R 用 3x3 旋转矩阵存, 避免欧拉角奇异问题."""
    xyz: np.ndarray                 # shape (3,), 米
    R:   np.ndarray                 # shape (3, 3)


class RobotStateReadError(RuntimeError):
    """Raised when the current robot state cannot be trusted."""


@dataclasses.dataclass
class LatestFrame:
    img: Optional[Image.Image] = None
    ts:  float = 0.0
    lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)


class TrajectoryLogger:
    """
    线程安全地缓存 VLA action 和实际 EE 位姿, 退出时一次性 dump.
    Python GIL 保证 list.append 原子, 不需要额外锁. 读取 (save) 只在主线程停完
    工作线程后进行, 也不会竞态.
    """

    def __init__(self) -> None:
        self.t0 = time.perf_counter()
        self.action_ts:  List[float] = []        # 相对 t0 的秒
        self.action_vec: List[np.ndarray] = []   # shape (7,), VLA 输出 delta
        self.ee_ts:      List[float] = []
        self.ee_xyz:     List[np.ndarray] = []   # shape (3,), 控制环每 tick 的真实 EE 位置
        self.ee_rpy:     List[np.ndarray] = []   # shape (3,), FK → 欧拉角

    def log_action(self, ts_abs: float, vec: np.ndarray) -> None:
        self.action_ts.append(ts_abs - self.t0)
        self.action_vec.append(np.asarray(vec, dtype=np.float64).copy())

    def log_ee(self, ts_abs: float, xyz: np.ndarray, R_mat: np.ndarray) -> None:
        self.ee_ts.append(ts_abs - self.t0)
        self.ee_xyz.append(np.asarray(xyz, dtype=np.float64).copy())
        self.ee_rpy.append(rotmat_to_euler(np.asarray(R_mat, dtype=np.float64)).copy())

    def save(self, out_dir: str) -> str:
        """把缓存一次性 dump 成 .npz, 返回文件路径. 画图交给 plot_trajectory.py."""
        out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
        ts_tag = time.strftime("%Y%m%d_%H%M%S")
        npz_path = out / f"traj_{ts_tag}.npz"

        av = np.array(self.action_vec) if self.action_vec else np.empty((0, 7))
        at = np.array(self.action_ts)
        ex = np.array(self.ee_xyz) if self.ee_xyz else np.empty((0, 3))
        er = np.array(self.ee_rpy) if self.ee_rpy else np.empty((0, 3))
        et = np.array(self.ee_ts)
        np.savez(npz_path, action_ts=at, action_vec=av, ee_ts=et, ee_xyz=ex, ee_rpy=er)
        print(f"[LOG] saved {len(at)} actions / {len(et)} ee samples → {npz_path}")
        print(f"[LOG] 画图: python plot_trajectory.py {npz_path}")
        return str(npz_path)


@dataclasses.dataclass
class LatestAction:
    vec: Optional[np.ndarray] = None     # shape (7,)
    ts:  float = 0.0
    inf_ms: float = 0.0                   # 上一次推理耗时, 用来自适应插值段长
    lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)


# ---------------------------------------------------------------------------
# 2. 位姿代数 (纯 numpy, 不引入 scipy)
# ---------------------------------------------------------------------------
def _Rx(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def _Ry(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def _Rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


_AXIS_FN = {"x": _Rx, "y": _Ry, "z": _Rz}


def euler_to_rotmat(rpy: np.ndarray, order: str = EULER_ORDER) -> np.ndarray:
    """
    欧拉角 (rad) → 3x3 旋转矩阵.

    rpy = [roll, pitch, yaw] 是约定的输入格式 (和数据采集一致).

    order='zyx' (数据采集约定):
        R = Rz(yaw) @ Ry(pitch) @ Rx(roll)
        这是 URDF / forward_kinematics.py 里的 _rpy_to_matrix 的约定.

    order='xyz' (旧约定, 保留兼容):
        R = Rx(roll) @ Ry(pitch) @ Rz(yaw)
    """
    roll, pitch, yaw = float(rpy[0]), float(rpy[1]), float(rpy[2])

    if order == "zyx":
        # R = Rz(yaw) @ Ry(pitch) @ Rx(roll)
        return _Rz(yaw) @ _Ry(pitch) @ _Rx(roll)
    elif order == "xyz":
        # R = Rx(roll) @ Ry(pitch) @ Rz(yaw)
        return _Rx(roll) @ _Ry(pitch) @ _Rz(yaw)
    else:
        raise NotImplementedError(f"euler_to_rotmat order={order} 尚未实现")


def rotmat_to_euler(R_mat: np.ndarray, order: str = EULER_ORDER) -> np.ndarray:
    """
    3x3 旋转矩阵 → 欧拉角 (rad).
    支持 'xyz' (intrinsic XYZ) 和 'zyx' (intrinsic ZYX, URDF/数据采集常用).
    """
    R = np.asarray(R_mat, dtype=np.float64)

    if order == "xyz":
        # R = Rx(a) @ Ry(b) @ Rz(c)
        # => R[0,2] = sin(b); R[0,0] = cos(b)*cos(c); R[0,1] = -cos(b)*sin(c)
        #    R[1,2] = -sin(a)*cos(b); R[2,2] = cos(a)*cos(b)
        sy = R[0, 2]
        sy = float(np.clip(sy, -1.0, 1.0))
        b = math.asin(sy)
        cy = math.cos(b)
        if abs(cy) > 1e-6:
            a = math.atan2(-R[1, 2], R[2, 2])
            c = math.atan2(-R[0, 1], R[0, 0])
        else:
            a = 0.0
            c = math.atan2(R[1, 0], R[1, 1])
        return np.array([a, b, c], dtype=np.float64)

    elif order == "zyx":
        # R = Rz(yaw) @ Ry(pitch) @ Rx(roll)
        # 这是数据采集 forward_kinematics.py 里的约定.
        # R[2,0] = -sin(pitch); R[0,0] = cos(yaw)*cos(pitch); R[1,0] = sin(yaw)*cos(pitch)
        # R[2,1] = cos(pitch)*sin(roll); R[2,2] = cos(pitch)*cos(roll)
        sy = -R[2, 0]
        sy = float(np.clip(sy, -1.0, 1.0))
        pitch = math.asin(sy)
        cy = math.cos(pitch)
        if abs(cy) > 1e-6:
            roll = math.atan2(R[2, 1], R[2, 2])
            yaw = math.atan2(R[1, 0], R[0, 0])
        else:
            # gimbal lock
            roll = math.atan2(-R[1, 2], R[1, 1])
            yaw = 0.0
        return np.array([roll, pitch, yaw], dtype=np.float64)

    else:
        raise NotImplementedError(f"rotmat_to_euler order={order} 尚未实现")


def compose_rotation(R_cur: np.ndarray, delta_rpy: np.ndarray, frame: str = "base") -> np.ndarray:
    """
    把姿态增量 delta_rpy 叠加到当前姿态 R_cur 上.

    frame = "base": 增量在基坐标系下表达 → R_new = dR @ R_cur
    frame = "tool": 增量在工具坐标系下表达 → R_new = R_cur @ dR

    具体选哪种, 看 hdf5_to_rlds.py 里算 delta 时是怎么做的.
    """
    dR = euler_to_rotmat(np.asarray(delta_rpy, dtype=np.float64), EULER_ORDER)
    if frame == "base":
        return dR @ np.asarray(R_cur, dtype=np.float64)
    if frame == "tool":
        return np.asarray(R_cur, dtype=np.float64) @ dR
    raise ValueError(f"unknown frame: {frame}")


def _rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """Shepperd 方法, 返回 [w, x, y, z]."""
    m00, m01, m02 = R[0, 0], R[0, 1], R[0, 2]
    m10, m11, m12 = R[1, 0], R[1, 1], R[1, 2]
    m20, m21, m22 = R[2, 0], R[2, 1], R[2, 2]
    tr = m00 + m11 + m22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m21 - m12) / s
        y = (m02 - m20) / s
        z = (m10 - m01) / s
    elif (m00 > m11) and (m00 > m22):
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / (np.linalg.norm(q) + 1e-12)


def _quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ], dtype=np.float64)


def _slerp(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    q0 = q0 / (np.linalg.norm(q0) + 1e-12)
    q1 = q1 / (np.linalg.norm(q1) + 1e-12)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        out = q0 + alpha * (q1 - q0)
        return out / (np.linalg.norm(out) + 1e-12)
    theta_0 = math.acos(dot)
    theta   = theta_0 * alpha
    s0 = math.sin(theta_0)
    return (math.sin(theta_0 - theta) / s0) * q0 + (math.sin(theta) / s0) * q1


def interp_pose(
    start_xyz: np.ndarray,
    end_xyz:   np.ndarray,
    R_start:   np.ndarray,
    R_end:     np.ndarray,
    alpha:     float,
) -> Tuple[np.ndarray, np.ndarray]:
    """位置线性插值, 旋转 SLERP."""
    a = float(np.clip(alpha, 0.0, 1.0))
    xyz = (1.0 - a) * np.asarray(start_xyz, dtype=np.float64) + a * np.asarray(end_xyz, dtype=np.float64)
    q0 = _rotmat_to_quat(np.asarray(R_start, dtype=np.float64))
    q1 = _rotmat_to_quat(np.asarray(R_end,   dtype=np.float64))
    q  = _slerp(q0, q1, a)
    return xyz, _quat_to_rotmat(q)


# ---------------------------------------------------------------------------
# 3. 安全限幅
# ---------------------------------------------------------------------------
def clip_step(
    cur_xyz: np.ndarray, tgt_xyz: np.ndarray,
    cur_R:   np.ndarray, tgt_R:   np.ndarray,
    max_m:   float = MAX_STEP_M,
    max_rad: float = MAX_STEP_RAD,
) -> Tuple[np.ndarray, np.ndarray]:
    """单控制周期限幅: 平移和旋转幅度都不超过给定上限."""
    cur_xyz = np.asarray(cur_xyz, dtype=np.float64)
    tgt_xyz = np.asarray(tgt_xyz, dtype=np.float64)
    cur_R   = np.asarray(cur_R,   dtype=np.float64)
    tgt_R   = np.asarray(tgt_R,   dtype=np.float64)

    dxyz = tgt_xyz - cur_xyz
    n = float(np.linalg.norm(dxyz))
    if n > max_m:
        dxyz = dxyz * (max_m / n)
    safe_xyz = cur_xyz + dxyz

    # 旋转限幅: 在 tool frame 里看 R_delta = cur_R^T @ tgt_R, 转成轴角截断
    R_delta = cur_R.T @ tgt_R
    q = _rotmat_to_quat(R_delta)
    w = float(np.clip(q[0], -1.0, 1.0))
    angle = 2.0 * math.acos(w)
    if angle > math.pi:        # 取短路径
        angle -= 2 * math.pi
    if abs(angle) > max_rad:
        scale = max_rad / abs(angle)
        # SLERP 回 identity 的比例
        q_clipped = _slerp(np.array([1.0, 0.0, 0.0, 0.0]), q, scale)
        safe_R = cur_R @ _quat_to_rotmat(q_clipped)
    else:
        safe_R = tgt_R
    return safe_xyz, safe_R


# ---------------------------------------------------------------------------
# 4. 相机 / 机械臂抽象基类
# ---------------------------------------------------------------------------
class CameraInterface:
    def read(self) -> Tuple[np.ndarray, float]:
        raise NotImplementedError

    def close(self) -> None:
        pass


class RobotInterface:
    def get_ee_pose(self) -> EEPose:
        raise NotImplementedError

    def servo_ee_pose(self, xyz: np.ndarray, R_mat: np.ndarray, duration: float) -> None:
        raise NotImplementedError

    def set_gripper(self, value: float) -> None:
        raise NotImplementedError

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# 5. RealSense D430 实现
# ---------------------------------------------------------------------------
class RealSenseD430Camera(CameraInterface):
    """
    Intel RealSense D430 / D435 等 D400 系列. 只取彩色流.
    默认 640x480 @ 30FPS, 直接返回原始图像 (和训练数据采集一致).
    """

    def __init__(
        self,
        width: int = CAM_WIDTH,
        height: int = CAM_HEIGHT,
        fps: int = 30,
        serial: Optional[str] = None,
    ) -> None:
        import pyrealsense2 as rs      # 延迟导入, 方便单测
        self._rs = rs

        self.pipeline = rs.pipeline()
        config = rs.config()
        if serial is not None:
            config.enable_device(serial)
        config.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
        self.profile = self.pipeline.start(config)

        # 丢掉前几帧自动曝光稳定期
        for _ in range(5):
            self.pipeline.wait_for_frames()

    def read(self) -> Tuple[np.ndarray, float]:
        frames = self.pipeline.wait_for_frames()
        color = frames.get_color_frame()
        if not color:
            raise RuntimeError("RealSense 丢帧: 未取到 color frame")
        img = np.asanyarray(color.get_data())  # uint8, (H, W, 3), RGB
        ts_ms = color.get_timestamp()          # 单位毫秒
        ts = ts_ms * 1e-3 if ts_ms else time.time()
        # 不做任何 crop/resize, 和训练数据采集保持一致
        return img, ts

    def close(self) -> None:
        try:
            self.pipeline.stop()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# 5b. 末端 USB 相机 (OpenCV / V4L2)
# ---------------------------------------------------------------------------
class USBCamera(CameraInterface):
    """
    通用 USB UVC 摄像头 (装在机械臂末端), 通过 OpenCV V4L2 后端抓帧.

    - 优先用 MJPG fourcc, 否则 30Hz @ 640x480 走 YUYV 在 USB2.0 上吃不下带宽,
      可能掉到 ~10fps. MJPG 大多数 UVC 相机都支持, 解码由 cv2 完成.
    - 给个 warmup 让自动曝光稳下来.
    - 输出 RGB uint8, 直接返回原始尺寸 (和训练数据采集一致).
    """

    def __init__(
        self,
        device: int = 0,
        width: int = CAM_WIDTH,
        height: int = CAM_HEIGHT,
        fps: int = 30,
        fourcc: str = "MJPG",
    ) -> None:
        import cv2
        self._cv2 = cv2

        # 先用 V4L2 后端, 不行回落到默认 (Windows / 不带 v4l2 的环境)
        cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap = cv2.VideoCapture(device)
        if not cap.isOpened():
            raise RuntimeError(f"USB 相机打不开: device={device}. "
                               f"用 `v4l2-ctl --list-devices` 确认设备号, 或检查权限 (用户加入 video 组).")

        # CAP_PROP_FOURCC 必须在设 size/fps 之前才能生效 (V4L2 后端 quirk)
        if fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS,          fps)
        # 缓冲区压到 1, 避免抓到老帧 (V4L2 默认 4 帧, 会导致 ~130ms 延迟)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        self.cap = cap

        # 丢前 5 帧, 等自动曝光稳定
        for _ in range(5):
            self.cap.read()

    def read(self) -> Tuple[np.ndarray, float]:
        ok, bgr = self.cap.read()
        if not ok or bgr is None:
            raise RuntimeError("USB 相机丢帧")
        ts = time.time()
        rgb = self._cv2.cvtColor(bgr, self._cv2.COLOR_BGR2RGB)
        # 不做任何 crop/resize, 和训练数据采集保持一致
        return rgb, ts

    def close(self) -> None:
        try:
            self.cap.release()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# 5c. 双相机包装: 水平拼接 (RealSense 主视角 + 末端 USB 腕视角)
# ---------------------------------------------------------------------------
class DualCamera(CameraInterface):
    """
    把两个 CameraInterface 采集到的 RGB 帧按训练流程拼接.

    远程训练代码 /home/ubuntu/Simulation/openvla/.../datasets.py 的 _maybe_concat_images:
        1. primary 和 wrist 保持原始高度 h
        2. 各自 resize 到 (primary.width // 2, h)
        3. 水平拼接回 (primary.width, h)

    对 640x480 采集帧来说, 训练输入是:
        RealSense 640x480 -> 320x480
        USB       640x480 -> 320x480
        concat             -> 640x480

    后续 resize/crop 交给 OpenVLA processor, 不在部署端提前拉伸到 224x224,
    否则会改变训练时的画面比例和物体形状.

    约定 (和训练对齐):
        - 默认: RealSense (primary) 在左, USB (secondary/wrist) 在右.
        - swap=True 时反过来.
    """

    def __init__(
        self,
        primary: CameraInterface,
        secondary: CameraInterface,
        swap: bool = False,
    ) -> None:
        self.primary   = primary
        self.secondary = secondary
        self.swap      = bool(swap)

    def read(self) -> Tuple[np.ndarray, float]:
        rgb_p, ts_p = self.primary.read()
        rgb_s, ts_s = self.secondary.read()

        img_p = Image.fromarray(rgb_p).convert("RGB")
        img_s = Image.fromarray(rgb_s).convert("RGB")

        h = img_p.height
        half_w = img_p.width // 2
        img_p_half = img_p.resize((half_w, h), Image.LANCZOS)
        img_s_half = img_s.resize((half_w, h), Image.LANCZOS)

        combined = Image.new("RGB", (half_w * 2, h))
        if self.swap:
            combined.paste(img_s_half, (0, 0))
            combined.paste(img_p_half, (half_w, 0))
        else:
            combined.paste(img_p_half, (0, 0))
            combined.paste(img_s_half, (half_w, 0))

        return np.array(combined), max(ts_p, ts_s)

    def close(self) -> None:
        for c in (self.primary, self.secondary):
            try:
                c.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# 6. Robstride 夹爪 (第 7 通道, 单自由度旋转电机带动齿条)
# ---------------------------------------------------------------------------
class GripperInterface:
    def set(self, value: float) -> None:
        """value: 0 = 全开, 1 = 全合."""
        raise NotImplementedError


class RobstrideGripper(GripperInterface):
    """
    URDF 里 l5_l6_urdf_asm 的夹爪是齿轮齿条, 用额外一颗 rs-0x 驱动.
    open/close 对应 2 个电机 position (rad), 实装前必须用示教标定.
    """

    def __init__(self, bus, motor_name: str, open_rad: float, close_rad: float,
                 kp: float = 20.0, kd: float = 1.0) -> None:
        self.bus = bus
        self.motor_name = motor_name
        self.open_rad = float(open_rad)
        self.close_rad = float(close_rad)
        self.kp = kp
        self.kd = kd
        self._last: Optional[float] = None

    def set(self, value: float) -> None:
        v = float(np.clip(value, 0.0, 1.0))
        target = self.open_rad + v * (self.close_rad - self.open_rad)
        # 只在目标跳变时下发, 避免刷爆总线
        if self._last is not None and abs(target - self._last) < 1e-3:
            return
        self.bus.write_operation_frame(self.motor_name, target, self.kp, self.kd)
        self._last = target


# ---------------------------------------------------------------------------
# 7. EL-A3 机械臂: Robstride CAN + IKpy
# ---------------------------------------------------------------------------
class ElA3RobstrideRobot(RobotInterface):
    """
    6 个 rs-00 电机通过 socket-CAN 驱动 EL-A3 的 L1~L6 关节, 可选第 7 个电机做夹爪.

    - FK/IK: 从 URDF 建 ikpy.Chain, 在 inference 线程发现的目标 EE pose 上做数值 IK.
    - MIT 模式下发: write_operation_frame(pos, kp, kd). kp/kd 需按实机调.
    - 实装时必须做的标定:
        * 每颗电机 homing_offset, direction  → 传入 RobstrideBus 的 calibration
        * 夹爪 open_rad / close_rad
        * 标定无误前务必空载低 kp 试跑.
    """

    # 电机名 (和 calibration 字典 key 对齐, 用户约定)
    MOTOR_NAMES:     Tuple[str, ...] = ("J1", "J2", "J3", "J4", "J5", "J6")
    # URDF 里的 joint 名 (只用于 ikpy Chain 匹配; 顺序和 MOTOR_NAMES 一一对应)
    URDF_JOINT_NAMES: Tuple[str, ...] = ("L1_joint", "L2_joint", "L3_joint",
                                         "L4_joint", "L5_joint", "L6_joint")

    # 默认标定: direction ∈ {+1, -1} 修正 URDF 关节正方向 vs 电机旋转正方向的一致性,
    # homing_offset (rad) 修正电机零位 vs URDF 零位的偏移. 真机前必须标!
    DEFAULT_CALIBRATION = {
        "J1":      {"direction": -1, "homing_offset": 0.0},
        "J2":      {"direction":  1, "homing_offset": 0.0},
        "J3":      {"direction": -1, "homing_offset": 0.0},
        "J4":      {"direction":  1, "homing_offset": 0.0},
        "J5":      {"direction": -1, "homing_offset": 0.0},
        "J6":      {"direction":  1, "homing_offset": 0.0},
        "gripper": {"direction":  1, "homing_offset": 0.0},
    }

    def __init__(
        self,
        urdf_path: str,
        can_channel: str,
        motor_ids: List[int],                       # 6 个 joint 电机 ID, 顺序 J1..J6
        calibration: Optional[dict] = None,         # {motor_name: {direction, homing_offset}}; None 用默认
        gripper_motor_id: Optional[int] = None,
        gripper_open_rad: float = 0.0,
        gripper_close_rad: float = 1.2,
        kp: float = 40.0,
        kd: float = 2.0,
        bitrate: int = 1000000,
        end_link_vector: Tuple[float, float, float] = (0.0, 0.0, 0.0755),
        position_only_ik: bool = False,
        servo_feedforward_torques: Optional[List[float]] = None,
        gripper_current_limit: Optional[float] = 0.5,
        gripper_torque_limit: Optional[float] = 0.6,
    ) -> None:
        from Python_Sample.robstride_dynamics import RobstrideBus, Motor, ParameterType
        from ikpy.chain import Chain                # noqa: F401  (延迟导入, 单测无依赖更友好)

        self.kp = kp
        self.kd = kd
        # 重力矩前馈 (URDF 坐标系, write_operation_frame 会按 calibration 折算方向)。
        # PD 不再需要用位置误差换取抗重力力矩, 消除负载下的跟踪下垂。
        if servo_feedforward_torques is not None:
            ff = np.asarray(servo_feedforward_torques, dtype=np.float64)
            if ff.shape[0] != len(self.MOTOR_NAMES):
                raise ValueError(f"servo_feedforward_torques 需要 {len(self.MOTOR_NAMES)} 个值, 收到 {ff}")
            self.servo_ff = ff
        else:
            self.servo_ff = np.zeros(len(self.MOTOR_NAMES), dtype=np.float64)
        self.position_only_ik = bool(position_only_ik)
        self._measured_position_param = ParameterType.MEASURED_POSITION

        # --- 1) 标定字典 ---
        # 用户可以只覆盖部分 key, 其它保留默认 (方便逐轴示教)
        cal = {k: dict(v) for k, v in self.DEFAULT_CALIBRATION.items()}
        if calibration:
            for k, v in calibration.items():
                cal.setdefault(k, {}).update(v)
        # 只保留真正要用的电机 key, 否则 RobstrideBus 里查表会漏
        active_keys = set(self.MOTOR_NAMES) | ({"gripper"} if gripper_motor_id is not None else set())
        cal = {k: v for k, v in cal.items() if k in active_keys}

        # --- 2) 电机总线 ---
        motors = {name: Motor(id=mid, model="rs-00")
                  for name, mid in zip(self.MOTOR_NAMES, motor_ids)}
        if gripper_motor_id is not None:
            motors["gripper"] = Motor(id=gripper_motor_id, model="rs-00")

        self.bus = RobstrideBus(
            channel=can_channel,
            motors=motors,
            calibration=cal,
            bitrate=bitrate,
        )
        self.bus.connect(handshake=False)

        # 上电清状态: disable → enable 循环清残留 fault latch.
        # Robstride 电机的 "position safety" fault 在 disable 时清除,
        # 但如果位置仍超范围, re-enable 后可能再次触发.
        # 因此做两轮: 第一轮 disable 清 fault, 第二轮 enable 启动.
        # 两轮之间留足时间让驱动器 MCU 完成状态机切换.
        time.sleep(0.3)
        for name in motors:
            try:
                self.bus.disable(name, wait=False)
            except Exception:
                pass
            time.sleep(0.02)

        time.sleep(0.3)
        # 再次 disable (双保险清 fault latch). receive_status_frame 会按电机 ID 过滤,
        # 不再每轴强制 flush, 避免总线持续有状态帧时误判为洪泛.
        for name in motors:
            try:
                self.bus.disable(name, wait=False)
            except Exception:
                pass
            time.sleep(0.02)

        time.sleep(0.2)
        self.bus._flush_rx_buffer()
        failed_motors = []
        for name in motors:
            try:
                self.bus.enable(name, wait=False)
            except Exception as e:
                print(f"[ROBOT] WARN: enable {name} 第一次失败 ({e}), 重试...")
                time.sleep(0.1)
                try:
                    self.bus.enable(name, wait=False)
                except Exception as e2:
                    print(f"[ROBOT] ERROR: enable {name} 重试仍失败: {e2}")
                    failed_motors.append(name)
            time.sleep(0.02)
        if failed_motors:
            print(
                f"[ROBOT] WARNING: 电机 {failed_motors} 启用失败, 将继续运行但这些关节可能异常.\n"
                f"  常见原因: 驱动器 fault 需要 24V 断电复位; 或机械限位.\n"
                f"  建议: 手动将机械臂拨到关节中段后重试."
            )

        # --- 3) 运动学链 (ikpy) ---
        # ikpy 只认 URDF joint 名, 和电机名解耦.
        # 注意: last_link_vector 会追加一个尾端虚拟 link, 所以 mask 必须基于"加过尾巴"
        # 的实际 link 列表来生成, 否则 active_links_mask 长度会对不齐报错.
        _probe = Chain.from_urdf_file(
            urdf_path,
            base_elements=["l1_urdf_urdf_asm"],
            last_link_vector=list(end_link_vector),
        )
        active_mask = [getattr(l, "name", "") in self.URDF_JOINT_NAMES for l in _probe.links]
        if sum(active_mask) != len(self.URDF_JOINT_NAMES):
            raise RuntimeError(
                f"URDF 解析后只找到 {sum(active_mask)} 个 active joint, "
                f"期望 {len(self.URDF_JOINT_NAMES)}. "
                f"links={[l.name for l in _probe.links]}"
            )
        self.chain = Chain.from_urdf_file(
            urdf_path,
            base_elements=["l1_urdf_urdf_asm"],
            active_links_mask=active_mask,
            last_link_vector=list[float](end_link_vector),
        )
        self._ikpy_len = len(self.chain.links)

        # --- 4) 夹爪 ---
        self.gripper: Optional[GripperInterface] = None
        if gripper_motor_id is not None:
            self.gripper = RobstrideGripper(
                self.bus, "gripper", gripper_open_rad, gripper_close_rad, kp=20.0, kd=1.0,
            )
            if gripper_torque_limit is not None:
                try:
                    self.bus.write("gripper", ParameterType.TORQUE_LIMIT, float(gripper_torque_limit))
                    self._gripper_torque_limit_set = True
                    print(f"[ROBOT] gripper torque limit = {float(gripper_torque_limit):.2f} N·m")
                except Exception as e:
                    print(f"[ROBOT] WARN: 写入夹爪力矩上限失败: {e}")

        # 命令角和测量角必须分开: 读反馈时若把测量值写回电机, 会把刚下发的目标拽回原地。
        self._joint_cmd = np.zeros(len(self.MOTOR_NAMES), dtype=np.float64)
        self._joint_meas = np.zeros(len(self.MOTOR_NAMES), dtype=np.float64)
        self._joint_state = self._joint_meas  # 兼容旧代码: 表示最近一次测量
        self._joint_state_has_command = False
        self._refresh_fault_printed: set = set()
        self._last_refresh_ok = False
        self._refresh_joint_state()

    # --- joint <-> ikpy 全链 向量转换 ------------------------------------
    def _joints_to_full(self, joints: np.ndarray) -> np.ndarray:
        out = np.zeros(self._ikpy_len, dtype=np.float64)
        j = 0
        for i, link in enumerate(self.chain.links):
            if link.name in self.URDF_JOINT_NAMES:
                out[i] = joints[j]
                j += 1
        return out

    def _full_to_joints(self, full: np.ndarray) -> np.ndarray:
        out = np.zeros(len(self.URDF_JOINT_NAMES), dtype=np.float64)
        j = 0
        for i, link in enumerate(self.chain.links):
            if link.name in self.URDF_JOINT_NAMES:
                out[j] = full[i]
                j += 1
        return out

    def _refresh_joint_state(self) -> None:
        # 读 6 个电机的反馈位置。控制期间不能发 kp=0/kd=0 的 MIT 探测帧，
        # 否则会短暂零力矩释放。已有保持/控制目标后, 重发的是命令角 _joint_cmd,
        # 读到的测量角只写入 _joint_meas, 绝不把测量值当成下一帧目标。
        ok = True
        for i, name in enumerate(self.MOTOR_NAMES):
            try:
                if self._joint_state_has_command:
                    self.bus.write_operation_frame(name, float(self._joint_cmd[i]), self.kp, self.kd,
                                                   torque=float(self.servo_ff[i]))
                    pos, _, _, _ = self.bus.read_operation_frame(name)
                else:
                    pos = float(self.bus.read(name, self._measured_position_param))
                    if self.bus.calibration:
                        calibration = self.bus.calibration[name]
                        pos = (pos - calibration["homing_offset"]) * calibration["direction"]
                self._joint_meas[i] = pos
                self._refresh_fault_printed.discard(name)
            except Exception as e:
                ok = False
                if name not in self._refresh_fault_printed:
                    print(f"[ROBOT] WARN: 读 {name} 失败, 保留上次值 {self._joint_meas[i]:+.4f}. {e}")
                    self._refresh_fault_printed.add(name)
        self._joint_state = self._joint_meas
        self._last_refresh_ok = ok

    # ------------- RobotInterface 实现 -----------------------------------
    def get_ee_pose(self) -> EEPose:
        self._refresh_joint_state()
        if not self._last_refresh_ok:
            raise RobotStateReadError("当前关节反馈读取失败，跳过本次基于旧位姿的 delta 叠加")
        q = self._safe_clip_initial(self._joint_meas)
        T = self.chain.forward_kinematics(self._joints_to_full(q))
        return EEPose(xyz=np.asarray(T[:3, 3], dtype=np.float64),
                      R=np.asarray(T[:3, :3], dtype=np.float64))

    def servo_ee_pose(self, xyz: np.ndarray, R_mat: np.ndarray, duration: float) -> None:
        # IK: warm-start, 用 all-orientation 模式
        target = np.eye(4)
        target[:3, 3]  = xyz
        target[:3, :3] = R_mat

        # 把当前关节角先钳到 URDF 限位内 (留 1e-4 rad epsilon 防浮点边界)
        # 再转成 ikpy 全链向量, 否则 scipy.least_squares 会 "Initial guess outside bounds".
        q_clamped = self._safe_clip_initial(self._joint_cmd if self._joint_state_has_command else self._joint_meas)
        full_init = self._joints_to_full(q_clamped)

        if self.position_only_ik:
            full_sol = self.chain.inverse_kinematics(
                target_position=xyz, initial_position=full_init,
            )
        else:
            try:
                full_sol = self.chain.inverse_kinematics_frame(
                    target, initial_position=full_init, orientation_mode="all",
                )
            except Exception:
                # 姿态不可达时退化成只匹配位置, 至少不丢步
                full_sol = self.chain.inverse_kinematics(
                    target_position=xyz, initial_position=full_init,
                )
        q_sol = self._full_to_joints(full_sol)

        # 限位保护 (URDF limits). 超限就钳制到合法区间.
        q_sol = self._clip_to_limits(q_sol)

        # 下发 MIT 帧. 一次 tick 6 帧 CAN, 1Mbps 下约 500us 级够用.
        # 这里传入的 q 是 URDF 坐标系的, RobstrideBus 会按 calibration 折算到电机原始角.
        for i, (name, q) in enumerate(zip(self.MOTOR_NAMES, q_sol)):
            self.bus.write_operation_frame(name, float(q), self.kp, self.kd,
                                           torque=float(self.servo_ff[i]))
        self._joint_cmd = q_sol
        self._joint_state_has_command = True

    def get_joint_positions(self) -> np.ndarray:
        """刷新并返回当前 6 个关节角 (URDF 坐标系, 经 calibration 还原), 与训练 joint_positions 同定义."""
        self._refresh_joint_state()
        if not self._last_refresh_ok:
            raise RobotStateReadError("当前关节反馈读取失败，跳过本次关节空间控制")
        return np.asarray(self._joint_meas, dtype=np.float64).copy()

    def servo_joint(self, q_target: np.ndarray, duration: float = DT_CTRL) -> None:
        """直接下发关节角目标 (绕过 IK). q_target 为 6 维 URDF 坐标系关节角, 会先做 URDF 限位 clip."""
        q = np.asarray(q_target, dtype=np.float64).copy()
        if q.shape[0] != len(self.MOTOR_NAMES):
            raise ValueError(f"servo_joint 需要 {len(self.MOTOR_NAMES)} 维关节角, 收到 {q.shape}")
        q = self._clip_to_limits(q)
        for i, (name, qi) in enumerate(zip(self.MOTOR_NAMES, q)):
            self.bus.write_operation_frame(name, float(qi), self.kp, self.kd,
                                           torque=float(self.servo_ff[i]))
        self._joint_cmd = q
        self._joint_state_has_command = True

    def set_gripper(self, value: float) -> None:
        if self.gripper is not None:
            self.gripper.set(value)

    def close(self) -> None:
        try:
            self.bus.disconnect(disable_torque=True)
        except Exception:
            pass

    # EL-A3.urdf 里的 6 个关节限位, 对应 L1..L6
    _JOINT_LIMITS: Tuple[Tuple[float, float], ...] = (
        (-2.79253,  2.79253),
        ( 0.0,      3.66519),
        (-4.01426,  0.0),
        (-1.5708,   1.5708),
        (-1.5708,   1.5708),
        (-1.5708,   1.5708),
    )

    def _clip_to_limits(self, q: np.ndarray) -> np.ndarray:
        out = np.array(q, dtype=np.float64, copy=True)
        for i, (lo, hi) in enumerate(self._JOINT_LIMITS):
            out[i] = float(np.clip(out[i], lo, hi))
        return out

    # IK 初值专用: 关节限位 + _BOUND_EPS rad 内边界, 满足 scipy 严格 open interval 要求.
    # 只有当真正偏离超过 _WARN_TOL (~6°) 时才报警, 避开编码器噪声/重力微下垂/末端弹性等正常抖动.
    _BOUND_EPS = 1e-4
    _WARN_TOL  = 0.1  # rad (~5.7°), 超过这个值才认为是真的标定问题

    def _safe_clip_initial(self, q: np.ndarray) -> np.ndarray:
        out = np.array(q, dtype=np.float64, copy=True)
        for i, (lo, hi) in enumerate(self._JOINT_LIMITS):
            v = float(out[i])
            lo_s, hi_s = lo + self._BOUND_EPS, hi - self._BOUND_EPS
            if v < lo_s - self._WARN_TOL or v > hi_s + self._WARN_TOL:
                name = self.MOTOR_NAMES[i]
                print(f"[ROBOT] WARNING: {name} 当前 {v:+.4f} rad 超出 URDF 限位 "
                      f"[{lo:+.4f}, {hi:+.4f}] 超过 {self._WARN_TOL:.2f} rad, "
                      f"可能标定确有偏差, 已夹到边界.")
            out[i] = float(np.clip(v, lo_s, hi_s))
        return out


# ---------------------------------------------------------------------------
# 8. 轨迹插值器: 把稀疏 VLA delta 展开成 30Hz waypoint 流
# ---------------------------------------------------------------------------
class TrajectoryInterpolator:
    def __init__(self, seg_T: float = DT_INF_EFFECTIVE, frame: str = "base") -> None:
        self.seg_T     = seg_T
        self.frame     = frame
        self.seg_t0    = 0.0
        self.xyz_start = None
        self.xyz_end   = None
        self.R_start   = None
        self.R_end     = None
        self.gripper   = 0.0
        self.active    = False

    def update(self, delta_action: np.ndarray, current_pose: EEPose, t_now: float) -> None:
        self.xyz_start = np.array(current_pose.xyz, dtype=np.float64)
        self.xyz_end   = self.xyz_start + delta_action[:3]
        self.R_start   = np.array(current_pose.R, dtype=np.float64)
        # 数据采集时 delta_rpy = eef[t+1,3:6] - eef[t,3:6]，是欧拉角直接相减。
        # 部署必须用相同的语义：欧拉角直接相加。
        cur_rpy = rotmat_to_euler(self.R_start, EULER_ORDER)
        new_rpy = cur_rpy + delta_action[3:6]
        self.R_end     = euler_to_rotmat(new_rpy, EULER_ORDER)
        self.gripper   = float(delta_action[6])
        self.seg_t0    = t_now
        self.active    = True

    def waypoint(self, t_now: float) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
        if not self.active:
            return None
        alpha = float(np.clip((t_now - self.seg_t0) / self.seg_T, 0.0, 1.0))
        xyz, R_mat = interp_pose(self.xyz_start, self.xyz_end, self.R_start, self.R_end, alpha)
        return xyz, R_mat, self.gripper


# ---------------------------------------------------------------------------
# 9. 三线程主循环
# ---------------------------------------------------------------------------
PROMPT_TEMPLATE = "In: What action should the robot take to {instruction}?\nOut:"


def camera_loop(cam: CameraInterface, latest: LatestFrame, stop: threading.Event) -> None:
    dt = 1.0 / CAMERA_HZ
    while not stop.is_set():
        t0 = time.perf_counter()
        try:
            rgb, ts = cam.read()
        except Exception as e:
            print(f"[CAM] read failed: {e}")
            time.sleep(0.05)
            continue
        img = Image.fromarray(rgb).convert("RGB")
        with latest.lock:
            latest.img = img
            latest.ts  = ts
        time.sleep(max(0.0, dt - (time.perf_counter() - t0)))


def inference_loop(
    model, processor, instruction: str, unnorm_key: Optional[str],
    latest_frame: LatestFrame, latest_action: LatestAction, stop: threading.Event,
    device: str = "cuda",
    logger: Optional[TrajectoryLogger] = None,
    enable_nudge: bool = True,
) -> None:
    import torch
    ema_action: Optional[np.ndarray] = None
    stuck_counter = 0
    while not stop.is_set():
        with latest_frame.lock:
            img = latest_frame.img
        if img is None:
            time.sleep(0.005)
            continue
        prompt = PROMPT_TEMPLATE.format(instruction=instruction.lower())
        t_inf0 = time.perf_counter()
        inputs = processor(prompt, img).to(device, dtype=torch.float16)
        action = model.predict_action(**inputs, unnorm_key=unnorm_key, do_sample=False)
        inf_ms = (time.perf_counter() - t_inf0) * 1000
        action = np.asarray(action, dtype=np.float64).reshape(-1)

        # action 级 sanity check: 超过 ACTION_MAX_* 视为野值, 按比例缩到阈值内,
        # 不直接扔, 免得控制环无 action 可吃.
        dxyz_norm = float(np.linalg.norm(action[:3]))
        drpy_norm = float(np.linalg.norm(action[3:6]))
        if dxyz_norm > ACTION_MAX_DXYZ:
            action[:3] *= (ACTION_MAX_DXYZ / dxyz_norm)
            print(f"[INF] action dxyz {dxyz_norm:.3f}m 超限, 已缩放")
        if drpy_norm > ACTION_MAX_DRPY:
            action[3:6] *= (ACTION_MAX_DRPY / drpy_norm)
            print(f"[INF] action drpy {drpy_norm:.3f}rad 超限, 已缩放")

        # 卡住检测: 模型连续输出近零 action → 叠加随机微扰打破死循环
        if dxyz_norm < STUCK_THRESHOLD_DXYZ:
            stuck_counter += 1
        else:
            stuck_counter = 0

        if enable_nudge and stuck_counter >= STUCK_WINDOW:
            # 只扰动 xyz 位置，不扰动旋转 (避免在万向锁区域引发姿态跳变)
            nudge_xyz = np.random.uniform(-NUDGE_MAGNITUDE_XYZ, NUDGE_MAGNITUDE_XYZ, size=3)
            action[:3] += nudge_xyz
            if stuck_counter % STUCK_WINDOW == 0:
                print(f"[INF] 检测到卡住 ({stuck_counter} 步), 施加微扰 "
                      f"dxyz={np.linalg.norm(nudge_xyz):.4f}m")

        # Temporal Ensemble (EMA): 平滑 action 输出, 防止突变.
        if ema_action is None:
            ema_action = action.copy()
        else:
            alpha = ACTION_EMA_ALPHA
            ema_action[:6] = alpha * action[:6] + (1 - alpha) * ema_action[:6]
            ema_action[6] = action[6]

        ts_now = time.perf_counter()
        with latest_action.lock:
            latest_action.vec = ema_action.copy()
            latest_action.ts  = ts_now
            latest_action.inf_ms = inf_ms
        if logger is not None:
            logger.log_action(ts_now, ema_action.copy())


def control_loop(
    robot: RobotInterface, interp: TrajectoryInterpolator,
    latest_action: LatestAction, stop: threading.Event,
    debug: bool = False,
    logger: Optional[TrajectoryLogger] = None,
    use_action_rotation: bool = True,
) -> None:
    last_applied_ts = -1.0
    # 自适应段长: 用 EMA 跟踪两次 action 到达间隔, 保证插值刚好铺满推理节拍,
    # 避免"冲刺-悬停"抖动. 初始给训练 DT, 上限给 3 倍保护.
    ema_arrival = DT_INF_EFFECTIVE
    EMA_ALPHA = 0.3

    # debug 统计
    tick = 0
    dbg_track_err_sum = 0.0
    dbg_clip_hit = 0
    dbg_last_print = time.perf_counter()

    while not stop.is_set():
        t0 = time.perf_counter()

        with latest_action.lock:
            act_ts  = latest_action.ts
            act_vec = latest_action.vec.copy() if latest_action.vec is not None else None
            inf_ms  = latest_action.inf_ms

        if act_vec is not None and act_ts > last_applied_ts:
            if last_applied_ts > 0.0:
                dt_arr = max(1e-3, act_ts - last_applied_ts)
                ema_arrival = (1 - EMA_ALPHA) * ema_arrival + EMA_ALPHA * dt_arr
                # 段长取 max(训练 DT, 实际到达间隔), 防止插得太快产生大跃迁;
                # 同时给 3 倍 DT 上限, 避免单次异常延迟把段拉得过长.
                interp.seg_T = float(np.clip(ema_arrival, DT_INF_EFFECTIVE, 3 * DT_INF_EFFECTIVE))
            try:
                current_pose = robot.get_ee_pose()
            except RobotStateReadError as e:
                print(f"[CTRL] skip action: {e}")
                time.sleep(max(0.0, DT_CTRL - (time.perf_counter() - t0)))
                continue
            if not use_action_rotation:
                act_vec = act_vec.copy()
                act_vec[3:6] = 0.0
            interp.update(act_vec, current_pose, t0)
            last_applied_ts = act_ts

            if debug:
                dxyz_norm = float(np.linalg.norm(act_vec[:3]))
                drpy_norm = float(np.linalg.norm(act_vec[3:6]))
                print(f"[ACT] dxyz={dxyz_norm:.4f}m drpy={drpy_norm:.4f}rad "
                      f"grip={act_vec[6]:+.2f} inf={inf_ms:.0f}ms seg_T={interp.seg_T*1000:.0f}ms")

        wp = interp.waypoint(t0)
        if wp is not None:
            wp_xyz, wp_R, grip = wp
            try:
                cur = robot.get_ee_pose()
            except RobotStateReadError as e:
                print(f"[CTRL] skip servo: {e}")
                time.sleep(max(0.0, DT_CTRL - (time.perf_counter() - t0)))
                continue
            safe_xyz, safe_R = clip_step(cur.xyz, wp_xyz, cur.R, wp_R)
            robot.servo_ee_pose(safe_xyz, safe_R, duration=DT_CTRL)
            robot.set_gripper(1.0 if grip > GRIPPER_CLOSE_TH else 0.0)

            if logger is not None:
                logger.log_ee(t0, cur.xyz, cur.R)

            if debug:
                track_err = float(np.linalg.norm(wp_xyz - cur.xyz))
                dbg_track_err_sum += track_err
                if not np.allclose(safe_xyz, wp_xyz):
                    dbg_clip_hit += 1
                tick += 1
                if t0 - dbg_last_print > 1.0:
                    hz = tick / max(1e-3, t0 - dbg_last_print)
                    print(f"[CTRL] {hz:.1f}Hz avg_track_err={dbg_track_err_sum/max(1,tick)*1000:.1f}mm "
                          f"clip_step_hit={dbg_clip_hit}/{tick} cur_xyz={cur.xyz}")
                    tick = 0
                    dbg_track_err_sum = 0.0
                    dbg_clip_hit = 0
                    dbg_last_print = t0

        time.sleep(max(0.0, DT_CTRL - (time.perf_counter() - t0)))


# ---------------------------------------------------------------------------
# 10. 模型加载 (复用 infer_quantized 的逻辑)
# ---------------------------------------------------------------------------
def build_model(model_path: str, quantize_4bit: bool = True):
    from infer_quantized import load_model
    return load_model(model_path, quantize_4bit=quantize_4bit)


# ---------------------------------------------------------------------------
# 11. 入口
# ---------------------------------------------------------------------------
def _parse_int_list(s: str) -> List[int]:
    return [int(x) for x in s.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenVLA on-vehicle real-time deployment (EL-A3 + D430)")
    # 模型
    parser.add_argument("--model_path",  type=str, required=True)
    parser.add_argument("--instruction", type=str, required=True)
    parser.add_argument("--unnorm_key",  type=str, default=None,
                        help="e.g. ela3_dataset. 必须和 finetune 时的数据集名一致")
    parser.add_argument("--no_quantize", action="store_true")
    parser.add_argument("--frame",       type=str, default="base", choices=["base", "tool"],
                        help="delta 参考系, 和训练数据定义保持一致")
    parser.add_argument("--warmup",      type=int, default=5)
    # 机械臂 / 总线
    parser.add_argument("--urdf_path",    type=str, default="./EL-A3/EL-A3.urdf")
    parser.add_argument("--can_channel",  type=str, default="can0")
    parser.add_argument("--motor_ids",    type=str, default="1,2,3,4,5,6",
                        help="L1..L6 的 CAN ID, 逗号分隔")
    parser.add_argument("--gripper_id",   type=int, default=None,
                        help="夹爪电机 ID, 不加就不控制夹爪")
    parser.add_argument("--gripper_open_rad",  type=float, default=0.0)
    parser.add_argument("--gripper_close_rad", type=float, default=1.2)
    parser.add_argument("--calibration_json",  type=str, default=None,
                        help='可选, JSON 文件. 形如 {"J1": {"direction": -1, "homing_offset": 0.0}, ...} '
                             '覆盖 ElA3RobstrideRobot.DEFAULT_CALIBRATION')
    parser.add_argument("--kp",           type=float, default=40.0)
    parser.add_argument("--kd",           type=float, default=5.0)
    # 相机 (RealSense 主视角)
    parser.add_argument("--cam_width",    type=int, default=640)
    parser.add_argument("--cam_height",   type=int, default=480)
    parser.add_argument("--cam_fps",      type=int, default=30)
    parser.add_argument("--cam_serial",   type=str, default=None)
    # 末端 USB 相机 (腕视角). 训练时和 RealSense 水平拼接后喂给 VLA.
    # 默认开启; 若没接 USB 可加 --no_usb_cam 退回单相机模式 (注意: 和训练分布不一致, 仅用来调试).
    parser.add_argument("--no_usb_cam",    action="store_true",
                        help="禁用末端 USB 相机, 只用 RealSense (会偏离训练分布, 仅调试)")
    parser.add_argument("--usb_device",    type=int, default=0,
                        help="USB 相机 V4L2 设备号, 一般 /dev/video<N> 的 N (用 v4l2-ctl --list-devices 确认)")
    parser.add_argument("--usb_width",     type=int, default=640)
    parser.add_argument("--usb_height",    type=int, default=480)
    parser.add_argument("--usb_fps",       type=int, default=30)
    parser.add_argument("--usb_fourcc",    type=str, default="MJPG",
                        help="V4L2 像素格式. MJPG 带宽友好, USB2.0 上 30fps@640x480 必备")
    parser.add_argument("--swap_cameras",  action="store_true",
                        help="把拼接顺序反过来 (USB 左, RealSense 右). 默认 RealSense 左, USB 右; "
                             "必须和训练数据约定一致, 不一致模型会乱")
    # 演习模式: 不真接硬件, 只验证模型推理和控制链路
    parser.add_argument("--dry_run",      action="store_true",
                        help="不连真实机械臂和相机, 用 dummy 代替, 主要用来 sanity check")
    parser.add_argument("--debug",        action="store_true",
                        help="打印每条 action 幅度、控制环频率、跟踪误差、clip_step 命中率")
    parser.add_argument("--log_dir",      type=str, default=None,
                        help="指定目录后, 会把每条 action 增量和每 tick 的实际 EE 位姿 "
                             "存成 .npz, 并尝试画 traj_*.png (需要 matplotlib)")
    args = parser.parse_args()

    assert Path(args.model_path).exists(), f"model_path 不存在: {args.model_path}"

    # --- 1) 加载模型 ---
    model, processor = build_model(args.model_path, quantize_4bit=not args.no_quantize)

    # --- 2) 热启动 ---
    import torch
    dummy = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
    prompt = PROMPT_TEMPLATE.format(instruction=args.instruction.lower())
    for _ in range(args.warmup):
        inputs = processor(prompt, dummy).to("cuda", dtype=torch.float16)
        _ = model.predict_action(**inputs, unnorm_key=args.unnorm_key, do_sample=False)
    print(f"[INFO] Warmup done ({args.warmup} runs)")

    # --- 3) 硬件接入 ---
    cam:   CameraInterface
    robot: RobotInterface

    if args.dry_run:
        print("[INFO] dry-run 模式, 使用 dummy 相机 / 机械臂")

        # dummy 输出和真实管线一致:
        # 双相机: DualCamera 输出 (224, 224); 单相机: (480, 640)
        dummy_H, dummy_W = (VLA_IMG_SIZE, VLA_IMG_SIZE) if not args.no_usb_cam else (CAM_HEIGHT, CAM_WIDTH)

        class _DummyCam(CameraInterface):
            def read(self):
                return np.random.randint(0, 255, (dummy_H, dummy_W, 3), dtype=np.uint8), time.time()

        class _DummyRobot(RobotInterface):
            def __init__(self):
                self._xyz = np.array([0.3, 0.0, 0.2])
                self._R   = np.eye(3)
            def get_ee_pose(self): return EEPose(self._xyz.copy(), self._R.copy())
            def servo_ee_pose(self, xyz, R_mat, duration):
                self._xyz, self._R = xyz, R_mat
            def set_gripper(self, value): pass

        cam = _DummyCam()
        robot = _DummyRobot()
    else:
        assert Path(args.urdf_path).exists(), f"urdf_path 不存在: {args.urdf_path}"
        motor_ids = _parse_int_list(args.motor_ids)
        assert len(motor_ids) == 6, f"需要 6 个 motor_ids, 收到 {motor_ids}"

        calibration = None
        if args.calibration_json is not None:
            import json
            with open(args.calibration_json, "r") as f:
                calibration = json.load(f)

        rs_cam = RealSenseD430Camera(
            width=args.cam_width, height=args.cam_height, fps=args.cam_fps,
            serial=args.cam_serial,
        )
        if args.no_usb_cam:
            print(f"[WARN] --no_usb_cam: 只用 RealSense, 输入是 {CAM_HEIGHT}x{CAM_WIDTH} 单图. "
                  f"训练数据是双相机各自resize再拼接的 {VLA_IMG_SIZE}x{VLA_IMG_SIZE}, "
                  f"这里和训练分布不一致, 仅供 sanity check.")
            cam = rs_cam
        else:
            usb_cam = USBCamera(
                device=args.usb_device,
                width=args.usb_width, height=args.usb_height, fps=args.usb_fps,
                fourcc=args.usb_fourcc,
            )
            cam = DualCamera(primary=rs_cam, secondary=usb_cam, swap=args.swap_cameras)
            side_left, side_right = ("USB", "RealSense") if args.swap_cameras else ("RealSense", "USB")
            print(f"[INFO] DualCamera 已启用: 左={side_left} 右={side_right}, "
                  f"各路独立resize→{VLA_IMG_SIZE}x{VLA_IMG_SIZE}→半宽拼接→{VLA_IMG_SIZE}x{VLA_IMG_SIZE}")

        robot = ElA3RobstrideRobot(
            urdf_path=args.urdf_path,
            can_channel=args.can_channel,
            motor_ids=motor_ids,
            calibration=calibration,
            gripper_motor_id=args.gripper_id,
            gripper_open_rad=args.gripper_open_rad,
            gripper_close_rad=args.gripper_close_rad,
            kp=args.kp, kd=args.kd,
        )

    # --- 4) 启动三线程 ---
    latest_frame  = LatestFrame()
    latest_action = LatestAction()
    interp        = TrajectoryInterpolator(seg_T=DT_INF_EFFECTIVE, frame=args.frame)
    stop          = threading.Event()
    logger        = TrajectoryLogger() if args.log_dir else None

    threads = [
        threading.Thread(target=camera_loop,
                         args=(cam, latest_frame, stop), daemon=True, name="cam"),
        threading.Thread(target=inference_loop,
                         kwargs=dict(model=model, processor=processor,
                                     instruction=args.instruction, unnorm_key=args.unnorm_key,
                                     latest_frame=latest_frame, latest_action=latest_action,
                                     stop=stop, logger=logger),
                         daemon=True, name="inf"),
        threading.Thread(target=control_loop,
                         kwargs=dict(robot=robot, interp=interp,
                                     latest_action=latest_action, stop=stop,
                                     debug=args.debug, logger=logger),
                         daemon=True, name="ctrl"),
    ]
    for t in threads:
        t.start()

    print("[INFO] Deployment running. Ctrl+C to stop.")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n[INFO] Stopping...")
        stop.set()
        for t in threads:
            t.join(timeout=2.0)
    finally:
        try:
            robot.close()
        except Exception:
            pass
        try:
            cam.close()
        except Exception:
            pass
        if logger is not None:
            try:
                logger.save(args.log_dir)
            except Exception as e:
                print(f"[LOG] save failed: {e}")


if __name__ == "__main__":
    main()
