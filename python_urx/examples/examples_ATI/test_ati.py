import time
import NetFT
import argparse
import subprocess

def set_local_ip(interface="eno1", ip="192.168.1.31", netmask="24"):
    """设置本机网口IP地址"""
    try:
        # 先检查当前IP
        cmd_check = f"ip addr show {interface} | grep 'inet '"
        result = subprocess.run(cmd_check, shell=True, capture_output=True, text=True)
        
        # 如果已经有正确的IP，直接返回
        if ip in result.stdout:
            print(f"本机IP已是 {ip}")
            return True
        
        # 清除旧IP并设置新IP
        cmd = f"sudo ip addr flush dev {interface} && sudo ip addr add {ip}/{netmask} dev {interface}"
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=5)
        if result.returncode != 0:
            print(f"设置IP失败: {result.stderr}")
            return False
        print(f"本机IP已设置为 {ip}")
        return True
    except Exception as e:
        print(f"设置IP异常: {e}")
        return False
    
def main(ip, duration, interval, tare_samples):
    print("Connecting to ATI Net F/T at", ip)
    sensor = NetFT.Sensor(ip)

    try:
        # 启动连续流并在后台线程接收
        sensor.sock.settimeout(2.0)
        sensor.startStreaming(handler=False)
        # 给线程一点时间开始接收
        time.sleep(0.2)

        # tare 校准
        if tare_samples and tare_samples > 0:
            print("Taring sensor ({} samples)...".format(tare_samples))
            sensor.tare(n=tare_samples)
            print("Tare done, mean:", sensor.mean)

        print("Reading for {} s, interval={} s".format(duration, interval))
        t_end = time.time() + duration
        while time.time() < t_end:
            try:
                meas = sensor.getMeasurement()  # 最新一条 measurement
                if meas is None:
                    print("no data yet")
                else:
                    # meas: [fx,fy,fz,tx,ty,tz]
                    fx, fy, fz, tx, ty, tz = meas
                    fz /= 1000000
                    print(f"F: ({fx:.4f}, {fy:.4f}, {fz:.4f})  T: ({tx:.4f}, {ty:.4f}, {tz:.4f})")
            except Exception as e:
                print("Read error:", e)
            time.sleep(interval)

    except KeyboardInterrupt:
        print("Interrupted by user")
    finally:
        # 停止流并关闭线程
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
    p.add_argument("--tare", type=int, default=10, help="number of samples to tare")
    args = p.parse_args()
    set_local_ip()
    main(args.ip, args.duration, args.interval, args.tare)