import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Rectangle


# --------------------------
# Lab settings (matched to your setup)
# --------------------------
mass_cart_with_masses = 0.7514  # kg (751.4 g from your measurement)
vi = 0.80  # m/s incoming speed
e = 0.95  # coefficient of restitution
theta_deg = 45.0  # force sensor axis angle relative to +x

t_total = 5.0  # s total collection time
fs_logger = 10.0  # Hz, LabQuest/Logger Pro collection rate
fs_true = 1000.0  # Hz, high-resolution internal physics simulation
collision_dt = 0.08  # s contact duration

noise_force = 0.15  # N force sensor noise scale
noise_position = 0.0020  # m baseline motion sensor noise at 10 Hz
impact_position_jitter = 0.0060  # m extra jitter near impact
motion_velocity_window = 2  # half-window for local slope fit (5-point total)
seed = 7

# Optional real-world effect knobs
force_sensor_tau = 0.03  # s first-order force sensor response
animation_frame_step = 5  # use every Nth high-res frame for playback

# Visual geometry (m)
sensor_x = 1.10
track_y = 0.00
cart_w = 0.16
cart_h = 0.10
x0 = 0.20


def half_sine_pulse(time, start, duration, peak):
    force = np.zeros_like(time)
    mask = (time >= start) & (time <= start + duration)
    tau = (time[mask] - start) / duration
    force[mask] = peak * np.sin(np.pi * tau)
    return force


def logistic_velocity(time, v_before, v_after, t_center, tau):
    return v_after + (v_before - v_after) / (1.0 + np.exp((time - t_center) / tau))


def piecewise_linear_position(time, x_at_tc, v_before, v_after, t_center):
    before = x_at_tc + v_before * (time - t_center)
    after = x_at_tc + v_after * (time - t_center)
    return np.where(time < t_center, before, after)


def mean_in_window(values, time, t_start, t_end):
    region = (time >= t_start) & (time <= t_end)
    if not np.any(region):
        return float("nan")
    return float(np.mean(values[region]))


def first_order_sensor_response(signal, dt, tau):
    out = np.zeros_like(signal)
    alpha = dt / (tau + dt)
    for i in range(1, signal.size):
        out[i] = out[i - 1] + alpha * (signal[i] - out[i - 1])
    return out


def local_linear_velocity(time, position, half_window_points):
    n = time.size
    velocity = np.zeros_like(position)
    for i in range(n):
        i0 = max(0, i - half_window_points)
        i1 = min(n, i + half_window_points + 1)
        tw = time[i0:i1]
        xw = position[i0:i1]
        if tw.size < 2:
            velocity[i] = velocity[i - 1] if i > 0 else 0.0
            continue
        t_mean = np.mean(tw)
        x_mean = np.mean(xw)
        denom = np.sum((tw - t_mean) ** 2)
        if denom == 0.0:
            velocity[i] = 0.0
        else:
            velocity[i] = np.sum((tw - t_mean) * (xw - x_mean)) / denom
    return velocity


def centered_window_average(time_hr, signal_hr, time_lr, window):
    out = np.zeros_like(time_lr)
    half = 0.5 * window
    for i, ti in enumerate(time_lr):
        mask = (time_hr >= ti - half) & (time_hr <= ti + half)
        if np.any(mask):
            out[i] = float(np.mean(signal_hr[mask]))
        else:
            out[i] = float(np.interp(ti, time_hr, signal_hr))
    return out


# --------------------------
# Time bases
# --------------------------
theta = np.deg2rad(theta_deg)
dt_true = 1.0 / fs_true
dt_logger = 1.0 / fs_logger

t_true = np.arange(0.0, t_total + dt_true, dt_true)
t = np.arange(0.0, t_total + dt_logger * 0.5, dt_logger)


# --------------------------
# Collision timing tied to geometry (syncs animation + graphs)
# --------------------------
cart_front_x0 = x0 + 0.5 * cart_w
t1 = (sensor_x - cart_front_x0) / vi
t2 = t1 + collision_dt
t_center = 0.5 * (t1 + t2)


# --------------------------
# True force from target impulse
# --------------------------
vf_target = -e * vi
impulse_target = mass_cart_with_masses * (vf_target - vi)
force_peak = impulse_target * np.pi / (2.0 * collision_dt)

force_true_x_hr = half_sine_pulse(t_true, t1, collision_dt, force_peak)
acc_true_x_hr = force_true_x_hr / mass_cart_with_masses


# --------------------------
# True dynamics at high resolution
# --------------------------
v_true_hr = np.zeros_like(t_true)
x_true_hr = np.zeros_like(t_true)
v_true_hr[0] = vi
x_true_hr[0] = x0

for i in range(1, t_true.size):
    v_true_hr[i] = v_true_hr[i - 1] + acc_true_x_hr[i - 1] * dt_true
    x_true_hr[i] = x_true_hr[i - 1] + v_true_hr[i - 1] * dt_true


# --------------------------
# Logger-Pro-like sampled signals (10 Hz)
# --------------------------
rng = np.random.default_rng(seed)

x_true = np.interp(t, t_true, x_true_hr)
v_true = np.interp(t, t_true, v_true_hr)
force_true_x = centered_window_average(t_true, force_true_x_hr, t, dt_logger)
acc_true_x = np.interp(t, t_true, acc_true_x_hr)

force_sensor_true = force_true_x * np.cos(theta)
force_sensor_filtered = first_order_sensor_response(
    force_sensor_true, dt_logger, force_sensor_tau
)
force_sensor_measured = force_sensor_filtered + rng.normal(
    0.0, noise_force, size=t.size
)

x_measured = x_true + rng.normal(0.0, noise_position, size=t.size)
impact_mask = np.abs(t - t_center) <= 0.12
impact_jitter = rng.normal(0.0, impact_position_jitter, size=t.size)
x_measured += impact_jitter * impact_mask.astype(float)
v_measured = local_linear_velocity(t, x_measured, motion_velocity_window)


# --------------------------
# Fit-friendly models for lab writeup
# --------------------------
vi_fit = mean_in_window(v_measured, t, t1 - 0.40, t1 - 0.10)
vf_fit = mean_in_window(v_measured, t, t2 + 0.10, t2 + 0.40)
x_at_tc = float(np.interp(t_center, t, x_measured))

# Broader than contact duration to mimic measured transition at 10 Hz
tau_logistic = 0.08

x_piecewise_model = piecewise_linear_position(t, x_at_tc, vi_fit, vf_fit, t_center)
v_logistic_model = logistic_velocity(t, vi_fit, vf_fit, t_center, tau_logistic)
a_logistic_model = np.gradient(v_logistic_model, dt_logger)
force_half_sine_model = half_sine_pulse(t, t1, collision_dt, force_peak) * np.cos(theta)


# --------------------------
# Impulse comparison
# --------------------------
i1_momentum = mass_cart_with_masses * (vf_fit - vi_fit)
i2_force_sensor = float(np.trapezoid(force_sensor_measured, t))
i2_force_corrected = i2_force_sensor / np.cos(theta)
i2_force_true_x = float(np.trapezoid(force_true_x, t))

percent_error_raw = abs(i2_force_sensor - i1_momentum) / abs(i1_momentum) * 100.0
percent_error_angle_corrected = (
    abs(i2_force_corrected - i1_momentum) / abs(i1_momentum) * 100.0
)

force_dip_time = float(t[np.argmin(force_sensor_measured)])
dvdt_measured = np.gradient(v_measured, dt_logger)
velocity_drop_time = float(t[np.argmin(dvdt_measured)])
force_sync_offset_ms = 1000.0 * (force_dip_time - t_center)
velocity_sync_offset_ms = 1000.0 * (velocity_drop_time - t_center)

print(f"Mass used (cart + card + masses): {mass_cart_with_masses:.4f} kg")
print(f"Logger Pro sample rate: {fs_logger:.1f} Hz")
print(f"Sensor angle theta: {theta_deg:.1f} deg")
print(f"Collision window: t1={t1:.3f} s to t2={t2:.3f} s")
print(f"I1 = m*Delta_v:                  {i1_momentum:.4f} N*s")
print(f"I2 = integral(F_sensor dt):      {i2_force_sensor:.4f} N*s")
print(f"I2 corrected by 1/cos(theta):    {i2_force_corrected:.4f} N*s")
print(f"Integral(true Fx dt):            {i2_force_true_x:.4f} N*s")
print(f"Percent error raw (I2 vs I1):    {percent_error_raw:.2f}%")
print(f"Percent error corrected:         {percent_error_angle_corrected:.2f}%")
print(f"Force dip time offset:           {force_sync_offset_ms:+.1f} ms")
print(f"Velocity drop time offset:       {velocity_sync_offset_ms:+.1f} ms")


# --------------------------
# Figure: animation + synced graphs
# --------------------------
fig = plt.figure(figsize=(13, 10))
gs = fig.add_gridspec(4, 2, width_ratios=[1.05, 1.95], height_ratios=[1, 1, 1, 1])

ax_anim = fig.add_subplot(gs[:, 0])
ax_x = fig.add_subplot(gs[0, 1])
ax_v = fig.add_subplot(gs[1, 1], sharex=ax_x)
ax_f = fig.add_subplot(gs[2, 1], sharex=ax_x)
ax_a = fig.add_subplot(gs[3, 1], sharex=ax_x)


# Animation pane
ax_anim.set_title("Cart collision with 45 deg force sensor")
x_min = min(float(np.min(x_true_hr)) - 0.25, sensor_x - 0.35)
x_max = max(float(np.max(x_true_hr)) + 0.25, sensor_x + 0.35)
ax_anim.set_xlim(x_min, x_max)
ax_anim.set_ylim(-0.35, 0.35)
ax_anim.set_aspect("equal", adjustable="box")
ax_anim.grid(True, alpha=0.25)
ax_anim.plot([x_min, x_max], [track_y, track_y], color="black", linewidth=1)

sensor_len = 0.22
sx0, sy0 = sensor_x, track_y
sx1 = sx0 + sensor_len * np.cos(theta)
sy1 = sy0 + sensor_len * np.sin(theta)
(sensor_line,) = ax_anim.plot([sx0, sx1], [sy0, sy1], color="tab:red", linewidth=4)
ax_anim.text(
    sx0 - 0.02,
    sy0 + 0.08,
    f"sensor axis theta={theta_deg:.0f} deg",
    fontsize=10,
    color="tab:red",
)

cart_patch = Rectangle(
    (float(x_true_hr[0]) - cart_w / 2.0, track_y - cart_h / 2.0),
    cart_w,
    cart_h,
    color="tab:blue",
    alpha=0.9,
)
ax_anim.add_patch(cart_patch)

vel_arrow = ax_anim.arrow(
    float(x_true_hr[0]),
    track_y + 0.14,
    0.12,
    0.0,
    width=0.01,
    color="tab:blue",
)


# Position graph
ax_x.set_title("Position vs time (Logger-Pro-like)")
ax_x.plot(
    t,
    x_measured,
    color="tab:blue",
    linewidth=1.2,
    marker="o",
    markersize=3,
    label="x measured",
)
ax_x.plot(
    t,
    x_piecewise_model,
    color="black",
    linewidth=1.5,
    linestyle="--",
    label="piecewise linear model",
)
ax_x.plot(t, x_true, color="tab:cyan", linewidth=1.0, alpha=0.7, label="x true sampled")
ax_x.set_ylabel("x (m)")
ax_x.grid(True, alpha=0.25)
ax_x.legend(loc="best")


# Velocity graph
ax_v.set_title("Velocity vs time (Logger-Pro-like)")
ax_v.plot(
    t,
    v_measured,
    color="tab:green",
    linewidth=1.2,
    marker="o",
    markersize=3,
    label="v measured",
)
ax_v.plot(
    t,
    v_logistic_model,
    color="black",
    linewidth=1.5,
    linestyle="--",
    label="logistic model",
)
ax_v.plot(
    t, v_true, color="tab:olive", linewidth=1.0, alpha=0.7, label="v true sampled"
)
ax_v.set_ylabel("v_x (m/s)")
ax_v.grid(True, alpha=0.25)
ax_v.legend(loc="best")


# Force graph
ax_f.set_title("Force vs time (Logger-Pro-like)")
ax_f.plot(
    t,
    force_sensor_measured,
    color="tab:red",
    linewidth=1.2,
    marker="o",
    markersize=3,
    label="F sensor measured",
)
ax_f.plot(
    t,
    force_half_sine_model,
    color="tab:orange",
    linewidth=1.5,
    linestyle="--",
    label="half-sine model (sensor axis)",
)
ax_f.plot(
    t,
    force_sensor_true,
    color="tab:pink",
    linewidth=1.0,
    alpha=0.7,
    label="F true sampled",
)
ax_f.set_ylabel("F (N)")
ax_f.grid(True, alpha=0.25)
ax_f.legend(loc="best")


# Acceleration graph
ax_a.set_title("Acceleration vs time")
ax_a.plot(
    t,
    acc_true_x,
    color="tab:brown",
    linewidth=1.2,
    marker="o",
    markersize=3,
    label="a true sampled",
)
ax_a.plot(
    t,
    a_logistic_model,
    color="black",
    linewidth=1.5,
    linestyle="--",
    label="dv/dt from logistic model",
)
ax_a.set_xlabel("t (s)")
ax_a.set_ylabel("a_x (m/s^2)")
ax_a.grid(True, alpha=0.25)
ax_a.legend(loc="best")


# Shared collision window + synced time markers
for axis in [ax_x, ax_v, ax_f, ax_a]:
    axis.axvspan(t1, t2, color="gray", alpha=0.15)

time_line_x = ax_x.axvline(0.0, color="k", alpha=0.5)
time_line_v = ax_v.axvline(0.0, color="k", alpha=0.5)
time_line_f = ax_f.axvline(0.0, color="k", alpha=0.5)
time_line_a = ax_a.axvline(0.0, color="k", alpha=0.5)


def update(frame):
    global vel_arrow

    cx = float(x_true_hr[frame])
    cart_patch.set_xy((cx - cart_w / 2.0, track_y - cart_h / 2.0))

    vel_arrow.remove()
    v_now = float(v_true_hr[frame])
    arrow_len = 0.18 * np.tanh(abs(v_now) / 0.6)
    vel_arrow = ax_anim.arrow(
        cx,
        track_y + 0.14,
        float(arrow_len * np.sign(v_now)),
        0.0,
        width=0.01,
        color="tab:blue",
    )

    t_now = float(t_true[frame])
    time_line_x.set_xdata([t_now, t_now])
    time_line_v.set_xdata([t_now, t_now])
    time_line_f.set_xdata([t_now, t_now])
    time_line_a.set_xdata([t_now, t_now])

    return (
        cart_patch,
        sensor_line,
        vel_arrow,
        time_line_x,
        time_line_v,
        time_line_f,
        time_line_a,
    )


animation_frames = np.arange(0, t_true.size, animation_frame_step)
ani = FuncAnimation(
    fig,
    update,
    frames=animation_frames,
    interval=1000.0 * dt_true * animation_frame_step,
    blit=False,
)

plt.tight_layout()
plt.show()
