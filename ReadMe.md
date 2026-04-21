## 串口连接如果报错没有权限

运行：

```
sudo chmod 777 /dev/ttyUSB0
```

##  如果是mesh-mind相机的库报错，如下:

```
OSError: /opt/mech-mind/mech-eye-sdk/lib/libpcl_kdtree.so.1.8: undefined symbol: LZ4_decompress_safe_continue
```

那你在你要运行程序的终端中执行如下：

```
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/liblz4.so.1
```
