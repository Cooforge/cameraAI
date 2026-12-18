'use strict';
/*
 * Camera AI đếm số lượng — chạy hoàn toàn trong trình duyệt.
 * Nhận diện: TensorFlow.js + COCO-SSD (80 loại vật thể).
 * Đếm vào/ra: bộ theo dõi tâm khung + đường đếm.
 */
(() => {
  /* ===== Tên đối tượng (COCO-SSD) bằng tiếng Việt ===== */
  const VI = {
    'person': 'Người', 'bicycle': 'Xe đạp', 'car': 'Ô tô', 'motorcycle': 'Xe máy', 'airplane': 'Máy bay',
    'bus': 'Xe buýt', 'train': 'Tàu hỏa', 'truck': 'Xe tải', 'boat': 'Thuyền', 'traffic light': 'Đèn giao thông',
    'fire hydrant': 'Trụ cứu hỏa', 'stop sign': 'Biển dừng', 'parking meter': 'Đồng hồ đỗ xe', 'bench': 'Ghế băng',
    'bird': 'Chim', 'cat': 'Mèo', 'dog': 'Chó', 'horse': 'Ngựa', 'sheep': 'Cừu', 'cow': 'Bò', 'elephant': 'Voi',
    'bear': 'Gấu', 'zebra': 'Ngựa vằn', 'giraffe': 'Hươu cao cổ', 'backpack': 'Ba lô', 'umbrella': 'Ô dù',
    'handbag': 'Túi xách', 'tie': 'Cà vạt', 'suitcase': 'Vali', 'frisbee': 'Đĩa ném', 'skis': 'Ván trượt tuyết',
    'snowboard': 'Ván trượt snowboard', 'sports ball': 'Quả bóng', 'kite': 'Diều', 'baseball bat': 'Gậy bóng chày',
    'baseball glove': 'Găng bóng chày', 'skateboard': 'Ván trượt', 'surfboard': 'Ván lướt sóng',
    'tennis racket': 'Vợt tennis', 'bottle': 'Chai', 'wine glass': 'Ly rượu', 'cup': 'Cốc', 'fork': 'Nĩa',
    'knife': 'Dao', 'spoon': 'Thìa', 'bowl': 'Bát', 'banana': 'Chuối', 'apple': 'Táo', 'sandwich': 'Bánh sandwich',
    'orange': 'Cam', 'broccoli': 'Súp lơ xanh', 'carrot': 'Cà rốt', 'hot dog': 'Xúc xích', 'pizza': 'Pizza',
    'donut': 'Bánh donut', 'cake': 'Bánh ngọt', 'chair': 'Ghế', 'couch': 'Ghế sofa', 'potted plant': 'Chậu cây',
    'bed': 'Giường', 'dining table': 'Bàn ăn', 'toilet': 'Bồn cầu', 'tv': 'Tivi', 'laptop': 'Laptop',
    'mouse': 'Chuột máy tính', 'remote': 'Điều khiển', 'keyboard': 'Bàn phím', 'cell phone': 'Điện thoại',
    'microwave': 'Lò vi sóng', 'oven': 'Lò nướng', 'toaster': 'Máy nướng bánh', 'sink': 'Bồn rửa',
    'refrigerator': 'Tủ lạnh', 'book': 'Sách', 'clock': 'Đồng hồ', 'vase': 'Lọ hoa', 'scissors': 'Kéo',
    'teddy bear': 'Gấu bông', 'hair drier': 'Máy sấy tóc', 'toothbrush': 'Bàn chải'
  };

  const GROUPS = {
    vehicle: new Set(['bicycle', 'car', 'motorcycle', 'bus', 'truck']),
    animal: new Set(['bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe']),
    food: new Set(['banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake'])
  };

  const DEFAULTS = {
    conf: 50, filter: 'all', lineOn: true, lineDir: 'h', linePos: 50,
    swap: false, model: 'lite_mobilenet_v2', facing: 'environment'
  };
  const STORE_KEY = 'camera-ai-counter:v1';
  const IS_MOBILE = /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent);
  const TRACK_TTL = 1500; // ms giữ lại một vật thể bị mất dấu

  /* ===== Phần tử giao diện ===== */
  const el = {};
  [
    'video', 'overlay', 'unit', 'stage', 'gate', 'gateTitle', 'gateMsg', 'gateBtn', 'status', 'statusText',
    'osdTime', 'fps', 'hudCount', 'statNow', 'statIn', 'statOut', 'statTotal', 'chips',
    'camBtn', 'pauseBtn', 'snapBtn', 'resetBtn', 'filter', 'conf', 'confVal', 'model',
    'lineOn', 'lineDir', 'linePos', 'linePosVal', 'dirHint', 'swapBtn', 'csvBtn', 'log', 'logEmpty'
  ].forEach((id) => { el[id] = document.getElementById(id); });

  /* ===== Cài đặt (lưu trong trình duyệt) ===== */
  function clamp(v, a, b) { return Math.min(b, Math.max(a, v)); }
  function readStore() {
    try { return JSON.parse(localStorage.getItem(STORE_KEY) || '{}') || {}; } catch (e) { return {}; }
  }
  function writeStore() {
    try { localStorage.setItem(STORE_KEY, JSON.stringify(S)); } catch (e) { /* bỏ qua */ }
  }
  function sanitize(o) {
    const s = Object.assign({}, DEFAULTS, o);
    s.conf = clamp(Number(s.conf) || DEFAULTS.conf, 20, 90);
    s.linePos = clamp(Number(s.linePos) || DEFAULTS.linePos, 10, 90);
    if (s.lineDir !== 'h' && s.lineDir !== 'v') s.lineDir = 'h';
    if (s.model !== 'lite_mobilenet_v2' && s.model !== 'mobilenet_v2') s.model = DEFAULTS.model;
    if (s.facing !== 'user' && s.facing !== 'environment') s.facing = DEFAULTS.facing;
    if (typeof s.filter !== 'string') s.filter = 'all';
    s.lineOn = !!s.lineOn;
    s.swap = !!s.swap;
    return s;
  }
  const S = sanitize(readStore());

  /* ===== Trạng thái ===== */
  let stream = null;
  let camToken = 0;
  let camReady = false;
  let camError = null;
  let mirror = false;
  let model = null;
  let loadingModel = false;
  let modelError = null;
  let paused = false;
  let lastW = 0;
  let lastH = 0;
  let tracks = [];
  let nextId = 1;
  let counts = { inn: 0, out: 0 };
  let events = [];
  let fpsAvg = 0;
  let fpsShownAt = 0;
  let chipsKey = '';
  let flashTimer = 0;

  function setText(node, value) {
    const v = String(value);
    if (node.textContent !== v) node.textContent = v;
  }

  /* ===== Bộ lọc đối tượng ===== */
  function buildFilter() {
    const sel = el.filter;
    sel.textContent = '';
    const quick = document.createElement('optgroup');
    quick.label = 'Chọn nhanh';
    [
      ['all', 'Tất cả vật thể'],
      ['class:person', 'Người'],
      ['group:vehicle', 'Xe cộ (xe đạp, xe máy, ô tô, xe buýt, xe tải)'],
      ['group:animal', 'Động vật'],
      ['group:food', 'Đồ ăn và trái cây']
    ].forEach(([value, label]) => {
      const o = document.createElement('option');
      o.value = value;
      o.textContent = label;
      quick.appendChild(o);
    });
    const each = document.createElement('optgroup');
    each.label = 'Từng loại';
    Object.keys(VI)
      .filter((k) => k !== 'person')
      .sort((a, b) => VI[a].localeCompare(VI[b], 'vi'))
      .forEach((k) => {
        const o = document.createElement('option');
        o.value = 'class:' + k;
        o.textContent = VI[k];
        each.appendChild(o);
      });
    sel.appendChild(quick);
    sel.appendChild(each);
    sel.value = S.filter;
    if (sel.value !== S.filter) { S.filter = 'all'; sel.value = 'all'; }
  }

  function matchesFilter(cls) {
    const f = S.filter;
    if (f === 'all') return true;
    if (f.indexOf('class:') === 0) return cls === f.slice(6);
    if (f.indexOf('group:') === 0) return !!GROUPS[f.slice(6)] && GROUPS[f.slice(6)].has(cls);
    return true;
  }

  /* ===== Camera ===== */
  function describeCamError(err) {
    const name = err && err.name;
    if (name === 'NotAllowedError' || name === 'PermissionDeniedError' || name === 'SecurityError') {
      return {
        title: 'Chưa được cấp quyền camera',
        msg: 'Bấm biểu tượng ổ khóa cạnh thanh địa chỉ, chọn Quyền → Camera → Cho phép, rồi bấm “Thử lại camera”.',
        retry: true
      };
    }
    if (name === 'NotFoundError' || name === 'DevicesNotFoundError' || name === 'OverconstrainedError') {
      return { title: 'Không tìm thấy camera', msg: 'Thiết bị không có camera hoặc camera đã bị tắt. Hãy kiểm tra rồi thử lại.', retry: true };
    }
    if (name === 'NotReadableError' || name === 'TrackStartError' || name === 'AbortError') {
      return { title: 'Không mở được camera', msg: 'Camera đang được ứng dụng hoặc tab khác sử dụng. Hãy đóng chúng rồi thử lại.', retry: true };
    }
    return { title: 'Không mở được camera', msg: (err && err.message) ? err.message : 'Đã có lỗi không xác định.', retry: true };
  }

  function stopCamera() {
    camToken++;
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
      stream = null;
    }
    el.video.srcObject = null;
    camReady = false;
  }

  function syncAspect() {
    const w = el.video.videoWidth;
    const h = el.video.videoHeight;
    if (w && h) el.unit.style.setProperty('--ar-num', (w / h).toFixed(4));
  }

  async function startCamera() {
    stopCamera();
    const my = camToken;
    camError = null;
    paused = false;
    el.pauseBtn.textContent = 'Tạm dừng';
    tracks = [];
    updateGate();
    updateStatus();

    if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      camError = {
        title: 'Không thể dùng camera',
        msg: 'Trình duyệt không hỗ trợ camera hoặc trang không chạy trên HTTPS. Hãy mở bằng liên kết GitHub Pages (https://) hoặc localhost.',
        retry: false
      };
      updateGate();
      updateStatus();
      return;
    }

    let s;
    try {
      s = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: { ideal: S.facing }, width: { ideal: 1280 }, height: { ideal: 720 } }
      });
    } catch (err) {
      if (my !== camToken) return;
      camError = describeCamError(err);
      updateGate();
      updateStatus();
      return;
    }
    if (my !== camToken) { s.getTracks().forEach((t) => t.stop()); return; }

    stream = s;
    const track = s.getVideoTracks()[0];
    track.addEventListener('ended', () => {
      if (stream !== s) return;
      camReady = false;
      camError = { title: 'Camera đã bị ngắt', msg: 'Kết nối với camera bị mất. Bấm “Thử lại camera” để mở lại.', retry: true };
      updateGate();
      updateStatus();
    });

    el.video.srcObject = s;
    try { await el.video.play(); } catch (e) { /* autoplay có thể bị chặn, video sẽ phát khi sẵn sàng */ }
    if (my !== camToken) return;

    const st = track.getSettings ? track.getSettings() : {};
    mirror = st.facingMode ? st.facingMode === 'user' : !IS_MOBILE;
    el.video.classList.toggle('mirror', mirror);
    camReady = true;
    syncAspect();
    updateGate();
    updateStatus();
  }

  /* ===== Mô hình AI ===== */
  async function loadModel() {
    if (loadingModel) return;
    loadingModel = true;
    modelError = null;
    model = null;
    updateGate();
    updateStatus();
    const base = S.model;
    try {
      if (typeof tf === 'undefined' || typeof cocoSsd === 'undefined') {
        throw new Error('Không tải được thư viện AI. Hãy kiểm tra kết nối mạng.');
      }
      await tf.ready();
      const m = await cocoSsd.load({ base });
      if (base === S.model) model = m;
    } catch (e) {
      modelError = e;
      console.error(e);
    }
    loadingModel = false;
    if (!modelError && !model) { loadModel(); return; } // người dùng đã đổi mô hình trong lúc tải
    updateGate();
    updateStatus();
  }

  /* ===== Màn chờ và trạng thái ===== */
  function updateGate() {
    let show = true;
    let busy = false;
    let title = '';
    let msg = '';
    let btn = '';
    if (camError) {
      title = camError.title;
      msg = camError.msg;
      btn = camError.retry ? 'Thử lại camera' : '';
    } else if (!camReady) {
      title = 'Đang mở camera…';
      msg = 'Hãy bấm “Cho phép” khi trình duyệt hỏi quyền truy cập camera.';
      busy = true;
    } else if (modelError) {
      title = 'Không tải được mô hình AI';
      msg = (modelError && modelError.message) ? modelError.message : 'Hãy kiểm tra kết nối mạng rồi thử lại.';
      btn = 'Tải lại mô hình';
    } else if (!model) {
      title = 'Đang tải mô hình AI…';
      msg = 'Lần đầu có thể mất vài giây, các lần sau sẽ nhanh hơn.';
      busy = true;
    } else {
      show = false;
    }
    el.gate.classList.toggle('show', show);
    el.gate.classList.toggle('busy', busy);
    el.gateTitle.textContent = title;
    el.gateMsg.textContent = msg;
    el.gateBtn.textContent = btn;
    el.gateBtn.hidden = !btn;
  }

  function backendName() {
    try {
      const b = tf.getBackend();
      return (b === 'webgl' || b === 'webgpu') ? 'GPU' : 'CPU';
    } catch (e) { return ''; }
  }

  function updateStatus() {
    let cls = 'busy';
    let text = 'Đang khởi động';
    if (camError) { cls = 'err'; text = 'Lỗi camera'; }
    else if (!camReady) { text = 'Đang mở camera'; }
    else if (modelError) { cls = 'err'; text = 'Lỗi mô hình AI'; }
    else if (!model) { text = 'Đang tải mô hình AI'; }
    else if (paused) { text = 'Tạm dừng'; }
    else { cls = 'live'; text = 'Đang đếm · ' + backendName(); }
    el.status.className = 'status ' + cls;
    el.statusText.textContent = text;
  }

  /* ===== Theo dõi vật thể và đếm qua đường ===== */
  function checkCross(t, W, H) {
    const horizontal = S.lineDir === 'h';
    const span = horizontal ? H : W;
    const L = (S.linePos / 100) * span;
    const dz = Math.max(6, span * 0.015); // vùng chết chống rung
    const d = (horizontal ? t.cy : t.cx) - L;
    if (Math.abs(d) <= dz) return;
    const side = d > 0 ? 1 : -1;
    if (t.side && t.side !== side) {
      const forward = side > 0; // trên→dưới hoặc trái→phải
      registerCross(t, forward !== S.swap ? 'in' : 'out');
    }
    t.side = side;
  }

  function registerCross(t, dir) {
    if (dir === 'in') counts.inn++; else counts.out++;
    events.push({ t: Date.now(), cls: t.cls, id: t.id, dir });
    if (events.length > 5000) events.shift();
    renderLog();
    flash(dir);
  }

  function updateTracks(dets, now, W, H) {
    const pairs = [];
    for (let ti = 0; ti < tracks.length; ti++) {
      const t = tracks[ti];
      for (let di = 0; di < dets.length; di++) {
        const d = dets[di];
        if (t.cls !== d.cls) continue;
        const dist = Math.hypot(t.cx - d.cx, t.cy - d.cy);
        const limit = Math.max(t.w, t.h, d.w, d.h) * 0.8 + 20;
        if (dist <= limit) pairs.push({ ti, di, dist });
      }
    }
    pairs.sort((a, b) => a.dist - b.dist);
    const usedT = new Set();
    const usedD = new Set();
    for (const p of pairs) {
      if (usedT.has(p.ti) || usedD.has(p.di)) continue;
      usedT.add(p.ti);
      usedD.add(p.di);
      const t = tracks[p.ti];
      const d = dets[p.di];
      t.cx = t.cx * 0.35 + d.cx * 0.65;
      t.cy = t.cy * 0.35 + d.cy * 0.65;
      t.x = d.x; t.y = d.y; t.w = d.w; t.h = d.h; t.score = d.score;
      t.last = now;
      if (S.lineOn) checkCross(t, W, H);
    }
    dets.forEach((d, di) => {
      if (usedD.has(di)) return;
      const t = {
        id: nextId++, cls: d.cls, score: d.score, x: d.x, y: d.y, w: d.w, h: d.h,
        cx: d.cx, cy: d.cy, side: 0, last: now
      };
      tracks.push(t);
      if (S.lineOn) checkCross(t, W, H); // chỉ ghi nhận phía ban đầu
    });
    tracks = tracks.filter((t) => now - t.last <= TRACK_TTL);
  }

  /* ===== Vẽ lên khung hình ===== */
  const colorCache = new Map();
  function classColor(cls) {
    if (!colorCache.has(cls)) {
      if (cls === 'person') {
        colorCache.set(cls, 'hsl(190, 95%, 56%)');
      } else {
        let h = 0;
        for (let i = 0; i < cls.length; i++) h = (h * 31 + cls.charCodeAt(i)) % 360;
        h = (h * 7) % 360;
        if (h > 40 && h < 80) h += 60; // tránh trùng màu vàng của đường đếm
        colorCache.set(cls, `hsl(${h}, 85%, 58%)`);
      }
    }
    return colorCache.get(cls);
  }

  function tag(ctx, text, ax, ay, bg, fs, alignX, alignY) {
    ctx.font = `600 ${fs}px "Barlow Condensed", "Barlow", system-ui, sans-serif`;
    const padX = fs * 0.45;
    const h = fs * 1.5;
    const w = ctx.measureText(text).width + padX * 2;
    let x = alignX === 'right' ? ax - w : ax;
    let y = alignY === 'bottom' ? ay - h : ay;
    x = Math.max(0, Math.min(ctx.canvas.width - w, x));
    y = Math.max(0, Math.min(ctx.canvas.height - h, y));
    ctx.fillStyle = bg;
    ctx.fillRect(x, y, w, h);
    ctx.fillStyle = '#ffffff';
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';
    ctx.fillText(text, x + padX, y + h / 2);
  }

  function drawLine(ctx, W, H, fs, lw) {
    const horizontal = S.lineDir === 'h';
    const L = (S.linePos / 100) * (horizontal ? H : W);
    ctx.save();
    ctx.lineWidth = lw;
    ctx.strokeStyle = '#ffd21f';
    ctx.setLineDash([lw * 5, lw * 3]);
    ctx.beginPath();
    if (horizontal) { ctx.moveTo(0, L); ctx.lineTo(W, L); } else { ctx.moveTo(L, 0); ctx.lineTo(L, H); }
    ctx.stroke();
    ctx.setLineDash([]);
    const fwd = S.swap ? 'Ra' : 'Vào';
    const back = S.swap ? 'Vào' : 'Ra';
    const colorOf = (n) => (n === 'Vào' ? '#087a5f' : '#cf3f27');
    const gap = lw * 2;
    if (horizontal) {
      tag(ctx, '↓ ' + fwd, gap * 2, L + gap, colorOf(fwd), fs, 'left', 'top');
      tag(ctx, '↑ ' + back, gap * 2, L - gap, colorOf(back), fs, 'left', 'bottom');
    } else {
      tag(ctx, fwd + ' →', L + gap, gap * 2, colorOf(fwd), fs, 'left', 'top');
      tag(ctx, '← ' + back, L - gap, gap * 2, colorOf(back), fs, 'right', 'top');
    }
    ctx.restore();
  }

  function drawTrack(ctx, t, W, fs, lw) {
    const color = classColor(t.cls);
    ctx.lineWidth = lw;
    ctx.strokeStyle = color;
    ctx.strokeRect(t.x, t.y, t.w, t.h);
    const label = `${VI[t.cls] || t.cls} #${t.id} · ${Math.round(t.score * 100)}%`;
    ctx.font = `600 ${fs}px "Barlow Condensed", "Barlow", system-ui, sans-serif`;
    const tw = ctx.measureText(label).width + fs * 0.9;
    const bh = fs * 1.5;
    const bx = Math.max(0, Math.min(t.x, W - tw));
    let by = t.y - bh;
    if (by < 0) by = t.y;
    ctx.fillStyle = color;
    ctx.fillRect(bx, by, tw, bh);
    ctx.fillStyle = '#0a1118';
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';
    ctx.fillText(label, bx + fs * 0.45, by + bh / 2);
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(t.cx, t.cy, Math.max(3, lw * 1.5), 0, Math.PI * 2);
    ctx.fill();
  }

  function drawFrame(active, W, H) {
    const ctx = el.overlay.getContext('2d');
    ctx.clearRect(0, 0, W, H);
    const cssW = el.overlay.clientWidth || W;
    const k = W / cssW; // giữ kích thước chữ cố định trên màn hình
    const fs = Math.max(12, Math.round(14 * k));
    const lw = Math.max(2, Math.round(2 * k));
    if (S.lineOn) drawLine(ctx, W, H, fs, lw);
    active.forEach((t) => drawTrack(ctx, t, W, fs, lw));
  }

  /* ===== Cập nhật số liệu ===== */
  function updateStats(active) {
    setText(el.hudCount, active.length);
    setText(el.statNow, active.length);
    setText(el.statIn, counts.inn);
    setText(el.statOut, counts.out);
    setText(el.statTotal, counts.inn + counts.out);

    const by = {};
    active.forEach((t) => { by[t.cls] = (by[t.cls] || 0) + 1; });
    const keys = Object.keys(by).sort((a, b) => by[b] - by[a] || a.localeCompare(b));
    const key = keys.map((k) => k + ':' + by[k]).join('|');
    if (key === chipsKey) return;
    chipsKey = key;
    el.chips.textContent = '';
    if (!keys.length) {
      const p = document.createElement('span');
      p.className = 'none';
      p.textContent = 'Chưa thấy vật thể nào trong khung hình.';
      el.chips.appendChild(p);
      return;
    }
    keys.forEach((k) => {
      const c = document.createElement('span');
      c.className = 'chip';
      const b = document.createElement('b');
      b.textContent = String(by[k]);
      c.append((VI[k] || k) + ' × ', b);
      el.chips.appendChild(c);
    });
  }

  function renderLog() {
    el.log.textContent = '';
    events.slice(-30).reverse().forEach((e) => {
      const li = document.createElement('li');
      li.className = e.dir;
      const b = document.createElement('b');
      b.textContent = e.dir === 'in' ? 'Vào' : 'Ra';
      const s = document.createElement('span');
      s.textContent = `${VI[e.cls] || e.cls} #${e.id}`;
      const tm = document.createElement('time');
      tm.textContent = new Date(e.t).toLocaleTimeString('vi-VN');
      li.append(b, s, tm);
      el.log.appendChild(li);
    });
    el.logEmpty.hidden = events.length > 0;
  }

  function flash(dir) {
    const stage = el.stage;
    stage.classList.remove('flash-in', 'flash-out');
    stage.classList.add(dir === 'in' ? 'flash-in' : 'flash-out');
    clearTimeout(flashTimer);
    flashTimer = setTimeout(() => stage.classList.remove('flash-in', 'flash-out'), 260);
    try { if (navigator.vibrate) navigator.vibrate(25); } catch (e) { /* bỏ qua */ }
  }

  function dirHintText() {
    const horizontal = S.lineDir === 'h';
    const a = horizontal ? 'trên xuống dưới' : 'trái sang phải';
    const b = horizontal ? 'dưới lên trên' : 'phải sang trái';
    return S.swap
      ? `Đi từ ${b} là Vào, từ ${a} là Ra.`
      : `Đi từ ${a} là Vào, từ ${b} là Ra.`;
  }

  /* ===== Xử lý một khung hình ===== */
  function processFrame(preds, now) {
    const W = el.video.videoWidth;
    const H = el.video.videoHeight;
    if (!W || !H) return;
    if (W !== lastW || H !== lastH) {
      lastW = W;
      lastH = H;
      tracks = [];
      syncAspect();
    }
    if (el.overlay.width !== W) el.overlay.width = W;
    if (el.overlay.height !== H) el.overlay.height = H;

    const min = S.conf / 100;
    const dets = [];
    for (const p of preds) {
      if (p.score < min || !matchesFilter(p.class)) continue;
      let x = p.bbox[0];
      const y = p.bbox[1];
      const w = p.bbox[2];
      const h = p.bbox[3];
      if (mirror) x = W - x - w; // làm việc trong toạ độ đang hiển thị
      dets.push({ cls: p.class, score: p.score, x, y, w, h, cx: x + w / 2, cy: y + h / 2 });
    }
    updateTracks(dets, now, W, H);
    const active = tracks.filter((t) => t.last === now);
    drawFrame(active, W, H);
    updateStats(active);
  }

  async function loop() {
    if (model && camReady && !paused && !document.hidden && el.video.readyState >= 2) {
      const t0 = performance.now();
      try {
        const preds = await model.detect(el.video, 50, 0.2);
        processFrame(preds, performance.now());
      } catch (e) {
        console.error(e);
      }
      const dt = performance.now() - t0;
      if (dt > 0) fpsAvg = fpsAvg ? fpsAvg * 0.9 + (1000 / dt) * 0.1 : 1000 / dt;
      const n = performance.now();
      if (n - fpsShownAt > 500) {
        fpsShownAt = n;
        setText(el.fps, Math.round(fpsAvg) + ' FPS');
      }
    }
    requestAnimationFrame(loop);
  }

  /* ===== Hành động ===== */
  function download(blob, name) {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = name;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 3000);
  }

  function stamp() {
    const d = new Date();
    const p = (n) => String(n).padStart(2, '0');
    return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`;
  }

  function snapshot() {
    const W = el.video.videoWidth;
    const H = el.video.videoHeight;
    if (!camReady || !W || !H) return;
    const c = document.createElement('canvas');
    c.width = W;
    c.height = H;
    const g = c.getContext('2d');
    if (mirror) { g.translate(W, 0); g.scale(-1, 1); }
    g.drawImage(el.video, 0, 0, W, H);
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.drawImage(el.overlay, 0, 0);
    c.toBlob((blob) => { if (blob) download(blob, `camera-ai-${stamp()}.png`); }, 'image/png');
  }

  function csvCell(v) {
    const s = String(v);
    return /[",\r\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
  }

  function exportCsv() {
    const rows = [['Thời gian', 'Đối tượng', 'Hướng', 'ID']];
    events.forEach((e) => {
      rows.push([new Date(e.t).toLocaleString('vi-VN'), VI[e.cls] || e.cls, e.dir === 'in' ? 'Vào' : 'Ra', e.id]);
    });
    const csv = '\uFEFF' + rows.map((r) => r.map(csvCell).join(',')).join('\r\n');
    download(new Blob([csv], { type: 'text/csv;charset=utf-8' }), `dem-so-luong-${stamp()}.csv`);
  }

  function resetCounts() {
    if ((counts.inn || counts.out) && !confirm('Đặt lại toàn bộ số đếm và nhật ký?')) return;
    counts = { inn: 0, out: 0 };
    events = [];
    tracks = [];
    nextId = 1;
    chipsKey = '';
    renderLog();
    const ctx = el.overlay.getContext('2d');
    ctx.clearRect(0, 0, el.overlay.width, el.overlay.height);
    updateStats([]);
  }

  function togglePause() {
    paused = !paused;
    if (paused) el.video.pause(); else el.video.play().catch(() => {});
    el.pauseBtn.textContent = paused ? 'Tiếp tục' : 'Tạm dừng';
    updateStatus();
  }

  /* ===== Khởi tạo ===== */
  function applySettingsToUI() {
    el.conf.value = S.conf;
    el.confVal.textContent = S.conf + '%';
    el.model.value = S.model;
    el.lineOn.checked = S.lineOn;
    el.lineDir.value = S.lineDir;
    el.linePos.value = S.linePos;
    el.linePosVal.textContent = S.linePos + '%';
    el.dirHint.textContent = dirHintText();
    document.body.classList.toggle('no-line', !S.lineOn);
  }

  function resetSides() { tracks.forEach((t) => { t.side = 0; }); }

  function bind() {
    el.conf.addEventListener('input', () => {
      S.conf = Number(el.conf.value);
      el.confVal.textContent = S.conf + '%';
      writeStore();
    });
    el.filter.addEventListener('change', () => { S.filter = el.filter.value; tracks = []; writeStore(); });
    el.model.addEventListener('change', () => {
      S.model = el.model.value;
      writeStore();
      if (!loadingModel) loadModel();
    });
    el.lineOn.addEventListener('change', () => {
      S.lineOn = el.lineOn.checked;
      document.body.classList.toggle('no-line', !S.lineOn);
      resetSides();
      writeStore();
    });
    el.lineDir.addEventListener('change', () => {
      S.lineDir = el.lineDir.value;
      el.dirHint.textContent = dirHintText();
      resetSides();
      writeStore();
    });
    el.linePos.addEventListener('input', () => {
      S.linePos = Number(el.linePos.value);
      el.linePosVal.textContent = S.linePos + '%';
      resetSides();
      writeStore();
    });
    el.swapBtn.addEventListener('click', () => {
      S.swap = !S.swap;
      el.dirHint.textContent = dirHintText();
      writeStore();
    });
    el.camBtn.addEventListener('click', () => {
      S.facing = S.facing === 'user' ? 'environment' : 'user';
      writeStore();
      startCamera();
    });
    el.pauseBtn.addEventListener('click', togglePause);
    el.snapBtn.addEventListener('click', snapshot);
    el.resetBtn.addEventListener('click', resetCounts);
    el.csvBtn.addEventListener('click', exportCsv);
    el.gateBtn.addEventListener('click', () => {
      if (camError) startCamera();
      else if (modelError) loadModel();
    });
    el.video.addEventListener('loadedmetadata', syncAspect);
    el.video.addEventListener('resize', syncAspect);
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) return;
      const track = stream && stream.getVideoTracks()[0];
      if (!stream || !track || track.readyState === 'ended') startCamera();
      else if (!paused) el.video.play().catch(() => {});
    });
    window.addEventListener('pagehide', stopCamera);
  }

  function tickClock() {
    el.osdTime.textContent = new Date().toLocaleString('vi-VN');
  }

  function init() {
    buildFilter();
    applySettingsToUI();
    bind();
    renderLog();
    updateStats([]);
    tickClock();
    setInterval(tickClock, 1000);
    updateGate();
    updateStatus();
    startCamera(); // tự động xin quyền camera ngay khi mở trang
    loadModel();
    requestAnimationFrame(loop);
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
