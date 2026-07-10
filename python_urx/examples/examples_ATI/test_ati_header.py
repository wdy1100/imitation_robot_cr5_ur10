import time
import NetFT
import argparse

def compute_tare_from_background(sensor, n):
    # 从 background handler 提取 n 个样本计算均值
    mean = [0.0] * 6
    got = 0
    timeout = time.time() + 5.0 + n * 0.1
    while got < n and time.time() < timeout:
        meas = sensor.measurement()
        if meas is not None:
            for i in range(6):
                mean[i] += meas[i]
            got += 1
        else:
            time.sleep(0.01)
    if got == 0:
        raise RuntimeError("No samples received for tare")
    mean = [x / float(got) for x in mean]
    sensor.mean = mean
    return mean

def main(ip, duration, interval, tare_samples):
    print("Connecting to ATI Net F/T at", ip)
    sensor = NetFT.Sensor(ip)
    # 推荐设置短超时，避免底层 socket 长时间阻塞（背景线程仍然工作）
    sensor.sock.settimeout(1.0)

    try:
        # 启用后台 handler 接收数据
        sensor.startStreaming(handler=True)
        # 给线程一点时间开始接收
        time.sleep(0.2)

        # 使用后台数据流计算 tare（不要调用 sensor.tare()，它会调用 receive()）
        if tare_samples and tare_samples > 0:
            print(f"Taring sensor ({tare_samples} samples) using background handler...")
            mean = compute_tare_from_background(sensor, tare_samples)
            print("Tare done, mean:", ["{:.6f}".format(x) for x in mean])

        print("Reading forces for {:.1f}s (interval {:.3f}s)".format(duration, interval))
        t_end = time.time() + duration
        while time.time() < t_end:
            meas = sensor.measurement()
            if meas is None:
                print("no data yet")
            else:
                fx, fy, fz = sensor.force()  # 返回前三个力分量
                fz /= 1000000  # 转换为牛顿
                print(f"F: ({fx:.6f}, {fy:.6f}, {fz:.6f})")
            time.sleep(interval)

    except KeyboardInterrupt:
        print("Interrupted by user")
    finally:
        try:
            sensor.stopStreaming()
        except Exception:
            pass
        print("Stopped")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ip", default="192.168.1.2", help="ATI Net F/T IP")
    p.add_argument("--duration", type=float, default=10.0, help="seconds to read")
    p.add_argument("--interval", type=float, default=0.05, help="read interval (s)")
    p.add_argument("--tare", type=int, default=10, help="number of samples to tare (using background handler)")
    args = p.parse_args()
    main(args.ip, args.duration, args.interval, args.tare)