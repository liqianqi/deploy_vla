"""
deploy_runtime.py

车载实时部署: 图像 + 指令 → OpenVLA → EE delta → IK → Robstride CAN → EL-A3 机械臂。

三线程结构: 
    camera_thread    —— RealSense D430, 30Hz 采彩色帧, 写入 LatestFrame
    inference_thread —— 异步跑 OpenVLA, 写入 LatestAction
    control_thread   —— 固定 30Hz 控制环, 从最新 action 生成 waypoint, IK, CAN 下发

action 约定 (和训练数据必须一致):
    action = [dx, dy, dz, droll, dpitch, dyaw, gripper]
        前 3 维: 末端位置增量 (米)
        中 3 维: 末端姿态增量 (rad, 欧拉角顺序由训练数据决定)
        第 7 维: 夹爪目标 (绝对, 0 = 开, 1 = 合)
    DT_INF_EFFECTIVE: 训练数据两帧之间的时间间隔 (秒), 不是实际推理延迟

硬件:
    机械臂 : EL-A3 (6 个 Robstride rs-00, 1 CAN 总线)
    相机   : Intel RealSense D430 (pyrealsense2)
    夹爪   : 第 7 个 Robstride 通道 (可换, 见 RobstrideGripper)

典型用法:
    sudo ip link set can0 up type can bitrate 1000000
    python deploy_runtime.py \
        --model_path /path/to/openvla_finetuned \
        --instruction "pick up the red cup" \
        --unnorm_key ela3_dataset \
        --can_channel can0 \
        --urdf_path ./EL-A3/EL-A3.urdf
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

# 训练数据采样周期 (秒). 对 `ela3_dataset` 要回到 hdf5_to_rlds.py 里确认.
DT_INF_EFFECTIVE     = 0.1

# 单控制周期安全上限 (防模型飞出去)
MAX_STEP_M           = 0.01        # 平移 1cm / tick
MAX_STEP_RAD         = 0.05        # 旋转 ~2.8° / tick

# 单次 VLA action 的合理上界 (防抽风). 训练数据 delta 通常 <3cm/<0.3rad per frame,
# 给 5 倍裕量足够; 超过就当野值, 落到 clip 里不入轨.
ACTION_MAX_DXYZ      = 0.15        # 米
ACTION_MAX_DRPY      = 0.60        # 弧度

# 夹爪阈值 (绝对目标 > 阈值 → 合)
GRIPPER_CLOSE_TH     = 0.5

# 欧拉角顺序, 必须和训练数据一致
EULER_ORDER          = "xyz"

# OpenVLA 输入分辨率 (processor 会再做一次 resize, 这里先裁成正方形)
VLA_IMG_SIZE         = 224


# ---------------------------------------------------------------------------
# 1. 数据结构
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class EEPose:
    """末端位姿. R 用 3x3 旋转矩阵存, 避免欧拉角奇异问题."""
    xyz: np.ndarray                 # shape (3,), 米
    R:   np.ndarray                 # shape (3, 3)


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
    约定: intrinsic rotations, 顺序为 order[0] → order[1] → order[2],
    合成为 R = R_{order[0]} @ R_{order[1]} @ R_{order[2]} (每一步对 body 轴旋转).
    这是 scipy 'XYZ' intrinsic 的约定, 和 OpenVLA 训练数据常用一致.
    """
    a0, a1, a2 = float(rpy[0]), float(rpy[1]), float(rpy[2])
    R0 = _AXIS_FN[order[0]](a0)
    R1 = _AXIS_FN[order[1]](a1)
    R2 = _AXIS_FN[order[2]](a2)
    return R0 @ R1 @ R2


def rotmat_to_euler(R_mat: np.ndarray, order: str = EULER_ORDER) -> np.ndarray:
    """
    3x3 旋转矩阵 → 欧拉角 (rad).
    当前只实现 order=='xyz' 的 intrinsic XYZ (最常见场景).
    其它 order 要用就扩展.
    """
    if order != "xyz":
        raise NotImplementedError(f"rotmat_to_euler order={order} 尚未实现, 需要时按需添加")
    R = np.asarray(R_mat, dtype=np.float64)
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
        # gimbal lock: 把 a 放 0, c 吸收全部 yaw
        a = 0.0
        c = math.atan2(R[1, 0], R[1, 1])
    return np.array([a, b, c], dtype=np.float64)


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
    默认 640x480 @ 30FPS, 中心方形裁剪后 resize 到 VLA_IMG_SIZE.
    """

    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        serial: Optional[str] = None,
        target_size: int = VLA_IMG_SIZE,
    ) -> None:
        import pyrealsense2 as rs      # 延迟导入, 方便单测
        self._rs = rs
        self.target_size = target_size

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

        # 中心方形裁剪 + resize 到正方形. 避免 processor 拉伸改变物体比例.
        h, w = img.shape[:2]
        s = min(h, w)
        y0 = (h - s) // 2
        x0 = (w - s) // 2
        img = img[y0:y0 + s, x0:x0 + s]
        if s != self.target_size:
            img = np.asarray(
                Image.fromarray(img).resize((self.target_size, self.target_size), Image.BILINEAR)
            )
        return img, ts

    def close(self) -> None:
        try:
            self.pipeline.stop()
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
    ) -> None:
        from Python_Sample.robstride_dynamics import RobstrideBus, Motor
        from ikpy.chain import Chain                # noqa: F401  (延迟导入, 单测无依赖更友好)

        self.kp = kp
        self.kd = kd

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
        self.bus.connect()

        # 上电清状态: 先 disable (清残留 fault latch) → 等驱动器稳定 → 再 enable.
        # 否则上次异常退出留的 fault 位不会自动清, 这次 enable 完立刻打 fault.
        time.sleep(0.3)
        for name in motors:
            try:
                self.bus.disable(name)
            except Exception as e:
                print(f"[ROBOT] WARN: 预 disable {name} 失败 (可忽略): {e}")
            time.sleep(0.02)

        time.sleep(0.1)
        failed_motors = []
        for name in motors:
            try:
                self.bus.enable(name)
            except Exception as e:
                print(f"[ROBOT] ERROR: enable {name} 失败: {e}")
                failed_motors.append(name)
            time.sleep(0.02)
        if failed_motors:
            raise RuntimeError(
                f"电机 {failed_motors} 启用失败. 常见原因:\n"
                f"  1) 驱动器 fault 需要 24V 断电复位;\n"
                f"  2) 机械限位上, 手动拨到中段再试;\n"
                f"  3) CAN 总线上另一颗电机占用 ID, scan_channel 确认.\n"
                f"具体 FAULT/WARNING 位看上面一行打印."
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

        # 缓存最近一次关节角 (URDF 坐标系下, 经过 calibration 还原), 给 IK 做 warm-start
        self._joint_state = np.zeros(len(self.MOTOR_NAMES), dtype=np.float64)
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
        # 读 6 个电机的反馈位置. Robstride 的 OPERATION_STATUS 是 "发即回",
        # write_operation_frame(kp=0, kd=0) 触发一次回报, read_operation_frame 收.
        # 这里拿到的 pos 已经被 RobstrideBus 按 calibration 还原到 URDF 坐标系.
        # 单颗电机 fault 时, 保留旧值, 控制环继续, 避免整条线程挂掉.
        for i, name in enumerate(self.MOTOR_NAMES):
            try:
                self.bus.write_operation_frame(name, self._joint_state[i], kp=0.0, kd=0.0)
                pos, _, _, _ = self.bus.read_operation_frame(name)
                self._joint_state[i] = pos
            except Exception as e:
                print(f"[ROBOT] WARN: 读 {name} 失败, 保留上次值 {self._joint_state[i]:+.4f}. {e}")

    # ------------- RobotInterface 实现 -----------------------------------
    def get_ee_pose(self) -> EEPose:
        self._refresh_joint_state()
        q = self._safe_clip_initial(self._joint_state)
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
        q_clamped = self._safe_clip_initial(self._joint_state)
        full_init = self._joints_to_full(q_clamped)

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
        for name, q in zip(self.MOTOR_NAMES, q_sol):
            self.bus.write_operation_frame(name, float(q), self.kp, self.kd)
        self._joint_state = q_sol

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
        self.R_end     = compose_rotation(self.R_start, delta_action[3:6], frame=self.frame)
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
) -> None:
    import torch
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

        ts_now = time.perf_counter()
        with latest_action.lock:
            latest_action.vec = action
            latest_action.ts  = ts_now
            latest_action.inf_ms = inf_ms
        if logger is not None:
            logger.log_action(ts_now, action)


def control_loop(
    robot: RobotInterface, interp: TrajectoryInterpolator,
    latest_action: LatestAction, stop: threading.Event,
    debug: bool = False,
    logger: Optional[TrajectoryLogger] = None,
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
            interp.update(act_vec, robot.get_ee_pose(), t0)
            last_applied_ts = act_ts

            if debug:
                dxyz_norm = float(np.linalg.norm(act_vec[:3]))
                drpy_norm = float(np.linalg.norm(act_vec[3:6]))
                print(f"[ACT] dxyz={dxyz_norm:.4f}m drpy={drpy_norm:.4f}rad "
                      f"grip={act_vec[6]:+.2f} inf={inf_ms:.0f}ms seg_T={interp.seg_T*1000:.0f}ms")

        wp = interp.waypoint(t0)
        if wp is not None:
            wp_xyz, wp_R, grip = wp
            cur = robot.get_ee_pose()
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
    parser.add_argument("--kp",           type=float, default=10.0)
    parser.add_argument("--kd",           type=float, default=1.0)
    # 相机
    parser.add_argument("--cam_width",    type=int, default=640)
    parser.add_argument("--cam_height",   type=int, default=480)
    parser.add_argument("--cam_fps",      type=int, default=30)
    parser.add_argument("--cam_serial",   type=str, default=None)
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

        class _DummyCam(CameraInterface):
            def read(self):
                return np.random.randint(0, 255, (VLA_IMG_SIZE, VLA_IMG_SIZE, 3), dtype=np.uint8), time.time()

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

        cam = RealSenseD430Camera(
            width=args.cam_width, height=args.cam_height, fps=args.cam_fps,
            serial=args.cam_serial, target_size=VLA_IMG_SIZE,
        )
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
