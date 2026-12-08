/* USB XR grip input and a small head-locked status display. */
"use strict";

const ui = id => document.getElementById(id);
const {token, deviceName} = window.picoConfig;
let sequence = window.picoConfig.sequence;
let lastReply = sequence;
let inFlight = false;
let session = null;
let robotLine = "等待 DDS 状态";
let xrLine = "请松开双握把";
let controlActive = false;
const options = [ui("base"), ui("head")];

function show(xr, robot = robotLine, active = false) {
  xrLine = xr;
  robotLine = robot;
  controlActive = active;
  ui("state").textContent = xr;
  ui("robot").textContent = robot;
}

async function post(packet, urgent = false) {
  if (inFlight && !urgent) return;
  if (!urgent) inFlight = true;
  const id = ++sequence;
  const abort = new AbortController();
  const deadline = setTimeout(() => abort.abort(), 190);
  try {
    const response = await fetch("/pico/pose", {
      method: "POST", headers: {"Content-Type": "application/json", "X-Postman-Session": token},
      body: JSON.stringify({...packet, sequence: id}), signal: abort.signal, keepalive: urgent,
    });
    if (!response.ok) throw Error(`HTTP ${response.status}`);
    const state = await response.json();
    if (id < lastReply) return;
    lastReply = id;
    const robot = state.robot || {};
    let line = robot.status || "等待 DDS 状态";
    if (Array.isArray(robot.hand_error_m)) {
      line += " · 末端误差 " + robot.hand_error_m.map(x => (x * 1000).toFixed(0)).join(" / ") + " mm";
    }
    show(state.xr, line, state.active);
  } catch (error) {
    if (id >= lastReply) {
      lastReply = id;
      show("连接中断 · 请松开双握把", `${error.message}`);
    }
  } finally {
    clearTimeout(deadline);
    if (!urgent) inFlight = false;
  }
}

function lose(label) {
  show(label);
  void post({tracked: false}, true);
}

const xyz = point => [point.x, point.y, point.z];
const xyzw = rotation => [rotation.x, rotation.y, rotation.z, rotation.w];

function handPose(xr, frame, space, side) {
  const input = Array.from(xr.inputSources).find(i => i.handedness === side);
  if (!input || !input.gripSpace || input.gamepad?.mapping !== "xr-standard") return null;
  const grip = input.gamepad.buttons[1];
  const pose = frame.getPose(input.gripSpace, space);
  if (!grip || !pose || pose.emulatedPosition) return null;
  return {pose: {p: xyz(pose.transform.position), q: xyzw(pose.transform.orientation)},
          grip: grip.pressed || grip.value > .68,
          stick: [input.gamepad.axes[2] || 0, input.gamepad.axes[3] || 0]};
}

function multiply(a, b) {
  const out = new Float32Array(16);
  for (let col = 0; col < 4; col++) for (let row = 0; row < 4; row++) {
    for (let k = 0; k < 4; k++) out[col * 4 + row] += a[k * 4 + row] * b[col * 4 + k];
  }
  return out;
}

function statusPanel(gl) {
  function shader(kind, source) {
    const shader = gl.createShader(kind);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
    return shader;
  }
  const program = gl.createProgram();
  gl.attachShader(program, shader(gl.VERTEX_SHADER,
    "attribute vec4 xyuv; varying vec2 uv; uniform mat4 mvp; void main(){uv=xyuv.zw;gl_Position=mvp*vec4(xyuv.xy,0.,1.);}"));
  gl.attachShader(program, shader(gl.FRAGMENT_SHADER,
    "precision mediump float; varying vec2 uv; uniform sampler2D panel; void main(){gl_FragColor=texture2D(panel,uv);}"));
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
  const vertices = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vertices);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([
    -.56, .25, 0, 0,  .56, .25, 1, 0,  -.56, -.25, 0, 1,  .56, -.25, 1, 1,
  ]), gl.STATIC_DRAW);
  const texture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  const xyuv = gl.getAttribLocation(program, "xyuv");
  const mvp = gl.getUniformLocation(program, "mvp");
  const canvas = document.createElement("canvas");
  canvas.width = 768;
  canvas.height = 344;
  const painter = canvas.getContext("2d");
  const offset = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,-.15,-1.55,1]);
  let label = "";
  function refresh() {
    const state = `${xrLine}\n${robotLine}\n${controlActive}`;
    if (state === label) return;
    label = state;
    painter.fillStyle = "#172337";
    painter.fillRect(0, 0, canvas.width, canvas.height);
    painter.fillStyle = "#eaf5ff";
    painter.font = "bold 36px sans-serif";
    painter.fillText(`Luna 680 · ${deviceName}`, 26, 57);
    painter.fillStyle = controlActive ? "#74f0bb" : "#ffd899";
    painter.font = "30px sans-serif";
    painter.fillText(xrLine.slice(0, 26), 26, 124);
    painter.fillStyle = "#c8dbed";
    painter.font = "24px sans-serif";
    painter.fillText(robotLine.slice(0, 30), 26, 180);
    painter.fillText(robotLine.slice(30, 60), 26, 214);
    painter.fillStyle = "#a8bed2";
    painter.fillText("双手握把启用 · 松开任一握把停止", 26, 288);
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, canvas);
  }
  return (layer, pose, passthrough) => {
    refresh();
    gl.bindFramebuffer(gl.FRAMEBUFFER, layer.framebuffer);
    gl.clearColor(.035, .052, .081, passthrough ? 0 : 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (!pose) return;
    gl.useProgram(program);
    gl.bindBuffer(gl.ARRAY_BUFFER, vertices);
    gl.vertexAttribPointer(xyuv, 4, gl.FLOAT, false, 0, 0);
    gl.enableVertexAttribArray(xyuv);
    gl.bindTexture(gl.TEXTURE_2D, texture);
    const placed = multiply(pose.transform.matrix, offset);
    for (const view of pose.views) {
      const viewport = layer.getViewport(view);
      gl.viewport(viewport.x, viewport.y, viewport.width, viewport.height);
      const transform = multiply(multiply(view.projectionMatrix, view.transform.inverse.matrix), placed);
      gl.uniformMatrix4fv(mvp, false, transform);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }
  };
}

async function enter(mode) {
  if (session) return;
  ui("vr").disabled = ui("ar").disabled = true;
  options.forEach(toggle => toggle.disabled = true);
  let xr;
  try {
    xr = await navigator.xr.requestSession(mode, {optionalFeatures: ["local-floor"]});
    session = xr;
    xr.addEventListener("end", () => {
      if (session !== xr) return;
      session = null;
      options.forEach(toggle => toggle.disabled = false);
      ui("vr").disabled = ui("ar").disabled = false;
      lose("XR 会话已结束");
    });
    xr.addEventListener("visibilitychange", () => {
      if (xr.visibilityState !== "visible") lose("头显失去焦点 · 请松开双握把");
    });
    xr.addEventListener("inputsourceschange", e => {
      if (e.removed.length) lose("手柄已断开 · 请松开双握把");
    });
    const space = await xr.requestReferenceSpace("local-floor").catch(() => xr.requestReferenceSpace("local"));
    space.addEventListener("reset", () => lose("空间已重定位 · 请松开双握把"));
    const gl = document.createElement("canvas").getContext("webgl", {xrCompatible: true, alpha: true});
    if (!gl) throw Error("WebGL 无法启动");
    await gl.makeXRCompatible();
    const layer = new XRWebGLLayer(xr, gl);
    xr.updateRenderState({baseLayer: layer});
    const draw = statusPanel(gl);
    let lastSend = -1000;
    let held = false;
    function frame(now, xrFrame) {
      if (session !== xr) return;
      xr.requestAnimationFrame(frame);
      const viewer = xrFrame.getViewerPose(space);
      draw(layer, viewer, mode === "immersive-ar");
      const left = handPose(xr, xrFrame, space, "left");
      const right = handPose(xr, xrFrame, space, "right");
      const tracked = Boolean(viewer && !viewer.emulatedPosition && left && right && xr.visibilityState === "visible");
      const nextHeld = tracked && left.grip && right.grip;
      const release = held && !nextHeld;
      held = nextHeld;
      if (!release && now - lastSend < 40) return;
      lastSend = now;
      if (!tracked) {
        void post({tracked: false}, release);
        return;
      }
      void post({tracked: true, left: left.pose, right: right.pose,
                 grips: [left.grip, right.grip], sticks: [...left.stick, right.stick[0]],
                 view: xyzw(viewer.transform.orientation), base: options[0].checked,
                 head: options[1].checked}, release);
    }
    xr.requestAnimationFrame(frame);
  } catch (error) {
    if (xr) await xr.end().catch(() => {});
    session = null;
    ui("vr").disabled = ui("ar").disabled = false;
    options.forEach(toggle => toggle.disabled = false);
    show("进入 WebXR 失败", error.message);
  }
}

document.addEventListener("visibilitychange", () => {
  if (session && document.hidden) lose("浏览器已切换 · 请松开双握把");
});
window.addEventListener("pagehide", () => { if (session) lose("页面已关闭"); });
ui("vr").onclick = () => enter("immersive-vr");
ui("ar").onclick = () => enter("immersive-ar");
if (navigator.xr) {
  navigator.xr.isSessionSupported("immersive-vr").then(supported => {
    ui("vr").disabled = !supported;
    show(supported ? "连接就绪 · 进入 VR" : `请在 ${deviceName} 浏览器打开此页面`);
  }).catch(error => show("WebXR 检查失败", error.message));
  navigator.xr.isSessionSupported("immersive-ar").then(supported => {
    ui("ar").hidden = !supported;
  }).catch(() => {});
} else {
  show(`需要 ${deviceName} 浏览器的 WebXR`, "在头显浏览器通过 USB 转发打开 localhost。");
}
