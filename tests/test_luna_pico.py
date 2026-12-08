"""PICO WebXR clutch, workspace axes, and tracking failure contracts."""

import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest

pytest.importorskip("mujoco", minversion="3.8.1")

from postman.luna.model import BASE_RATE
from postman.luna.pico_input import PicoInput
from postman.luna.pico_usb import headset, keep_usb_awake
from postman.luna.web import Operator


def sample(grips=None):
    return {"tracked": True, "grips": grips if grips is not None else [False, False],
            "left": {"p": [-.2, 1.2, -.6], "q": [0., 0., 0., 1.]},
            "right": {"p": [.2, 1.2, -.6], "q": [0., 0., 0., 1.]},
            "view": [0., 0., 0., 1.], "sticks": [0., 0., 0.], "base": True, "head": True}


def test_control_mapping_from_webxr_to_robot():
    stream = PicoInput()
    assert not stream.update(sample([True, True]), 0.).enabled
    assert not stream.update(sample(), .01).enabled
    initial = stream.update(sample([True, True]), .02)
    assert initial.enabled and initial.reanchor
    np.testing.assert_array_equal(initial.values, np.zeros(17))
    move = sample([True, True])
    move["left"]["p"] = [-.24, 1.23, -.65]
    move["left"]["q"] = [0., np.sin(.07), 0., np.cos(.07)]
    move["sticks"] = [0., -1., 0.]
    cmd = stream.update(move, .06)
    assert cmd.enabled and not cmd.reanchor
    np.testing.assert_allclose(cmd.values[:6], [.05, .04, .03, 0, 0, .14], atol=1e-10)
    np.testing.assert_allclose(cmd.values[12:15], [.6 * BASE_RATE[0], 0, 0])


def test_squeeze_timeout_and_tracking_discontinuity_require_release():
    stream = PicoInput()
    stream.update(sample(), 0.)
    assert stream.update(sample([True, True]), .04).enabled
    assert not stream.update(sample([True, True]), .30).enabled
    assert not stream.update(sample([True, True]), .34).enabled
    assert not stream.update(sample([False, True]), .36).enabled
    assert not stream.update(sample([True, True]), .40).enabled
    stream.update(sample(), .44)
    assert stream.update(sample([True, True]), .48).reanchor
    jump = sample([True, True])
    jump["right"]["p"][1] += 1.
    assert not stream.update(jump, .52).enabled
    assert not stream.update(sample([True, True]), .56).enabled
    stream.update(sample(), .60)
    assert stream.update(sample([True, True]), .64).enabled
    assert not stream.update({"tracked": False}, .68).enabled
    assert not stream.update(sample([True, True]), .72).enabled


def test_pico_http_token_order_and_invalid_tracking_close_lease():
    operator = Operator(0, pico=True)
    url = f"http://127.0.0.1:{operator.server.server_address[1]}"
    try:
        with urlopen(url) as response:
            assert 'src="/pico.js"' in response.read().decode()
        token = operator._token

        def submit(seq, data, *, origin=url, bearer=token):
            req = Request(url + "/pico/pose", json.dumps({**data, "sequence": seq}).encode(),
                          {"X-Postman-Session": bearer, "Origin": origin})
            with urlopen(req, timeout=1) as response:
                return json.load(response)

        with pytest.raises(HTTPError, match="403"):
            submit(2, sample(), origin="https://example.test")
        with pytest.raises(HTTPError, match="403"):
            submit(2, sample(), bearer="wrong token")
        assert not submit(3, sample())['active']
        assert submit(4, sample([True, True]))['active']
        assert operator.jog().reanchor == 1
        assert submit(3, sample())['active']  # stale release cannot mask a fresh command
        invalid = sample([True, True])
        invalid["left"]["p"][0] = float("nan")
        assert not submit(5, invalid)['active']
        assert not submit(6, sample([True, True]))['active']
        submit(7, sample())
        assert submit(8, sample([True, True]))['active']
        assert operator.jog().reanchor == 2
        assert not submit(9, sample([True, False]))['active']
    finally:
        operator.close()


def test_quest_usb_discovery_and_keep_awake_preserves_other_power_flags(monkeypatch):
    setting = "stay_on_while_plugged_in"
    values = {"ro.product.manufacturer": "Oculus", "ro.product.brand": "oculus",
              "ro.product.model": "Quest 3", setting: "5"}
    commands = []

    def adb(_binary, *args):
        commands.append(args)
        if args == ("devices", "-l"):
            return "List of devices attached\nquest-serial device usb:1-1"
        assert args[:3] == ("-s", "quest-serial", "shell")
        if args[3] == "getprop":
            return values[args[4]]
        if args[-3:] == ("get", "global", setting):
            return values[setting]
        assert args[-4:] == ("put", "global", setting, "7")
        values[setting] = args[-1]
        return ""

    monkeypatch.setattr("postman.luna.pico_usb.run", adb)
    assert headset("adb", None, "quest") == ("quest-serial", "Quest 3")
    with pytest.raises(ValueError, match="USB PICO"):
        headset("adb", None, "pico")
    keep_usb_awake("adb", "quest-serial")
    assert values[setting] == "7"
    keep_usb_awake("adb", "quest-serial")
    assert sum("put" in cmd for cmd in commands) == 1
