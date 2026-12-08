"""Forward a verified headset's localhost to the POSTMAN USB XR service."""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path
from urllib.request import urlopen


def run(adb: str, *args: str) -> str:
    return subprocess.check_output([adb, *args], text=True, timeout=10,
                                   stderr=subprocess.STDOUT).strip()


def devices(adb: str) -> dict[str, str]:
    result = {}
    for line in run(adb, "devices", "-l").splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[1] in ("device", "offline", "unauthorized", "no"):
            result[fields[0]] = fields[1]
    return result


def headset(adb: str, requested: str | None, device: str = "pico") -> tuple[str, str]:
    listed = devices(adb)
    label = "Meta Quest" if device == "quest" else "PICO"
    if not listed:
        raise ValueError(f"ADB 未枚举到 {label}，检查开发者模式、数据线和 USB 调试授权。")
    if requested and requested not in listed:
        raise ValueError("指定的头显序列号当前不可见。")
    if requested and listed[requested] != "device":
        raise ValueError(f"指定头显的 ADB 状态为 {listed[requested]}，请在头显中确认授权。")
    choices = []
    for serial, state in listed.items():
        # This is a USB-only transport. A wireless ADB port is intentionally not selected.
        if state != "device" or ":" in serial or (requested and requested != serial):
            continue
        manufacturer = run(adb, "-s", serial, "shell", "getprop", "ro.product.manufacturer")
        brand = run(adb, "-s", serial, "shell", "getprop", "ro.product.brand")
        model = run(adb, "-s", serial, "shell", "getprop", "ro.product.model")
        vendor = (manufacturer + " " + brand).casefold()
        if device == "quest":
            known_vendor = any(name in vendor for name in ("meta", "oculus"))
            matches = "quest" in model.casefold() and known_vendor
        else:
            matches = "pico" in (vendor + " " + model.casefold())
            matches = matches or bool(requested and "bytedance" in vendor)
        if matches:
            choices.append((serial, model or brand or manufacturer))
    if len(choices) != 1:
        states = ", ".join(sorted(set(listed.values())))
        raise ValueError(f"需要一台已授权的 USB {label}。当前 ADB 状态 {states}。"
                         "多台设备可使用 --serial 指定头显。")
    return choices[0]


def keep_usb_awake(adb: str, serial: str) -> None:
    setting = "stay_on_while_plugged_in"
    current = run(adb, "-s", serial, "shell", "settings", "get", "global", setting)
    if current not in ("null", "") and not current.isdecimal():
        raise ValueError("无法读取头显当前的供电唤醒设置。")
    flags = int(current) if current.isdecimal() else 0
    expected = flags | 2
    if expected != flags:
        run(adb, "-s", serial, "shell", "settings", "put", "global", setting, str(expected))
    actual = run(adb, "-s", serial, "shell", "settings", "get", "global", setting)
    if not actual.isdecimal() or (int(actual) & expected) != expected:
        raise ValueError("USB 供电保持唤醒的回读校验失败。")


def main(default_device: str = "pico") -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adb", help="path to Android platform-tools adb")
    parser.add_argument("--device", choices=("pico", "quest"), default=default_device)
    parser.add_argument("--serial", help="USB headset serial if multiple devices are connected")
    parser.add_argument("--port", type=int, default=8786)
    parser.add_argument("--no-open", action="store_true", help="leave opening the URL to the user")
    parser.add_argument("--stay-awake", action="store_true", help="keep awake on USB power")
    args = parser.parse_args()
    local = Path("build/android-tools/platform-tools/adb").resolve()
    adb = args.adb or shutil.which("adb") or (str(local) if local.is_file() else None)
    if not adb:
        parser.error("ADB 未安装，使用 --adb 指定 Android platform-tools 的 adb。")
    if not 1024 <= args.port <= 65535:
        parser.error("choose an application port from 1024 to 65535")
    try:
        serial, model = headset(adb, args.serial, args.device)
        if args.stay_awake:
            keep_usb_awake(adb, serial)
            print(f"{model} · USB 供电保持唤醒已写入并回读验证", flush=True)
        url = f"http://localhost:{args.port}/"
        with urlopen(f"http://127.0.0.1:{args.port}/pico.js", timeout=3) as response:
            source = response.read(8192)
            signatures = (b"USB XR grip input", b"PICO Browser WebXR grip input")
            if not any(signature in source for signature in signatures):
                raise ValueError("该端口尚未运行 POSTMAN USB XR 遥操。")
        mapping = f"tcp:{args.port}"
        existing = run(adb, "-s", serial, "reverse", "--list")
        if not any(line.split()[-2:] == [mapping, mapping] for line in existing.splitlines()):
            run(adb, "-s", serial, "reverse", "--no-rebind", mapping, mapping)
        actual = run(adb, "-s", serial, "reverse", "--list")
        if not any(line.split()[-2:] == [mapping, mapping] for line in actual.splitlines()):
            raise ValueError("ADB 转发未建立。")
        print(f"{model} · USB ADB · {url}", flush=True)
        if not args.no_open:
            result = run(adb, "-s", serial, "shell", "am", "start", "-W", "-a",
                         "android.intent.action.VIEW", "-d", url)
            print(result)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f"{error}\n")


def quest_main() -> None:
    main("quest")


if __name__ == "__main__":
    main()
