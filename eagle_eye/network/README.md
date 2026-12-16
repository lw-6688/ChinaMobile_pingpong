# 鹰眼配网热点与强制门户

Orin NX 开机后不自动连接任何已保存 Wi-Fi，由 `eagle-netd` 启动设备热点 `OrinNX`（NetworkManager 连接配置 `OrinHotspot`）和强制门户 `http://10.42.0.1/`。手机或电脑连接热点后会自动弹出配网页；连接场馆 Wi-Fi 成功后切换为普通无线终端，失败会自动恢复热点。管理台提供“切换配网热点”按钮，重启设备也会回到配网热点。

## 文件与安装位置

| 文件 | 安装位置 |
| --- | --- |
| `netd.py`、`portal.html` | `/usr/local/lib/eagle-eye/` |
| `eagle-netd.service` | `/etc/systemd/system/eagle-netd.service` |
| `eagle-captive.conf` | `/etc/NetworkManager/dnsmasq-shared.d/eagle-captive.conf` |

`portal.key` / `portal.crt` 是每台设备生成的自签证书，不进入仓库；放在 `/usr/local/lib/eagle-eye/` 下并设置私钥权限 600。

## 板端安装步骤

```bash
sudo install -d /usr/local/lib/eagle-eye
sudo install -m 755 netd.py /usr/local/lib/eagle-eye/netd.py
sudo install -m 644 portal.html /usr/local/lib/eagle-eye/portal.html
sudo install -m 644 eagle-netd.service /etc/systemd/system/eagle-netd.service
sudo install -m 644 eagle-captive.conf /etc/NetworkManager/dnsmasq-shared.d/eagle-captive.conf

# 在系统时钟正确的主机上生成后 copy 到板端，或确认板端时钟正确后再生成
openssl req -x509 -newkey rsa:2048 -nodes \
  -keyout portal.key -out portal.crt -days 3650 -subj '/CN=eagle-eye.local'
sudo install -m 600 portal.key /usr/local/lib/eagle-eye/portal.key
sudo install -m 644 portal.crt /usr/local/lib/eagle-eye/portal.crt

# avahi-daemon.conf 的 [server] 段加入 host-name=eagle-eye 后重启 avahi-daemon
sudo systemctl restart avahi-daemon

# 关闭所有 Wi-Fi 配置的自动连接，避免重启后自动连到旧局域网
nmcli -t -f UUID,TYPE con show | awk -F: '$2=="802-11-wireless"{print $1}' | \
  xargs -r -n1 nmcli con modify uuid connection.autoconnect no

sudo systemctl daemon-reload
sudo systemctl enable --now eagle-netd
sudo journalctl -u eagle-netd -n 20 --no-pager
```

热点模式下管理台为 `http://10.42.0.1:8080/admin`；配网成功后为 `http://eagle-eye.local:8080/admin` 或 `http://<新IP>:8080/admin`。
