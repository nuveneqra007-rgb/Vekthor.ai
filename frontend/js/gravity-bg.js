// ==============================================================================
// VEKTHOR AI — GRAVITY DISTORTION STARFIELD & WELCOME CENTERING CONTROLLER
// Lightweight 60fps 2D Canvas (zero WebGL overhead, pauses off-tab)
// ==============================================================================
(function () {
  const canvas = document.getElementById('gravity-canvas');
  const viewport = document.querySelector('.chat-viewport');
  const welcomeHero = document.getElementById('welcome-hero');
  const inputContainer = document.querySelector('.input-container');

  if (!canvas || !viewport) return;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  let W = 0;
  let H = 0;
  let isWelcome = true;
  let lensStrength = 1;
  let rafId = 0;
  let visible = document.visibilityState === 'visible';

  function syncWelcomeState() {
    if (!welcomeHero) {
      isWelcome = false;
      viewport.classList.remove('is-welcome');
      return;
    }
    const hidden =
      welcomeHero.style.display === 'none' ||
      welcomeHero.hidden ||
      getComputedStyle(welcomeHero).display === 'none';
    isWelcome = !hidden;
    viewport.classList.toggle('is-welcome', isWelcome);
  }

  function resize() {
    const rect = viewport.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    W = Math.max(1, Math.round(rect.width));
    H = Math.max(1, Math.round(rect.height));
    canvas.width = Math.floor(W * dpr);
    canvas.height = Math.floor(H * dpr);
    canvas.style.width = `${W}px`;
    canvas.style.height = `${H}px`;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  resize();
  syncWelcomeState();

  const STARS = Array.from({ length: 165 }, () => ({
    x: Math.random(),
    y: Math.random(),
    r: 0.6 + Math.random() * 1.35,
    a: 0.22 + Math.random() * 0.62,
    tw: Math.random() * Math.PI * 2,
    sp: 0.008 + Math.random() * 0.016,
  }));

  const STREAKS = Array.from({ length: 135 }, () => ({
    angle: Math.random() * Math.PI * 2,
    ring: Math.random(),
    speed: 0.0028 + Math.random() * 0.0055,
    len: 0.06 + Math.random() * 0.14,
    width: 0.75 + Math.random() * 1.45,
    alpha: 0.16 + Math.random() * 0.56,
  }));

  function render() {
    rafId = 0;
    if (!visible) return;

    const targetLens = isWelcome ? 1 : 0;
    lensStrength += (targetLens - lensStrength) * 0.08;

    ctx.fillStyle = '#030305';
    ctx.fillRect(0, 0, W, H);

    // Ambient deep-space starfield
    const starDim = 0.42 + lensStrength * 0.58;
    for (let i = 0; i < STARS.length; i++) {
      const s = STARS[i];
      if (!reducedMotion) s.tw += s.sp;
      const alpha = s.a * (0.65 + 0.35 * Math.sin(s.tw)) * starDim;
      ctx.fillStyle = `rgba(255,255,255,${alpha.toFixed(3)})`;
      ctx.beginPath();
      ctx.arc(s.x * W, s.y * H, s.r, 0, Math.PI * 2);
      ctx.fill();
    }

    // Swirling gravitational distortion around the live prompt pill
    if (lensStrength > 0.015) {
      let cx = W * 0.5;
      let cy = H * 0.54;
      let baseRx = Math.min(410, W * 0.44);
      let baseRy = 76;

      if (inputContainer) {
        const vpRect = viewport.getBoundingClientRect();
        const boxRect = inputContainer.getBoundingClientRect();
        if (boxRect.width > 0 && boxRect.height > 0) {
          cx = boxRect.left - vpRect.left + boxRect.width * 0.5;
          cy = boxRect.top - vpRect.top + boxRect.height * 0.5;
          baseRx = boxRect.width * 0.54;
          baseRy = Math.max(58, boxRect.height * 0.76);
        }
      }

      const grad = ctx.createRadialGradient(cx, cy, baseRy * 0.45, cx, cy, baseRx * 1.32);
      grad.addColorStop(0, `rgba(255,255,255,${(0.10 * lensStrength).toFixed(3)})`);
      grad.addColorStop(0.45, `rgba(210,220,235,${(0.045 * lensStrength).toFixed(3)})`);
      grad.addColorStop(1, 'rgba(3,3,5,0)');
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, W, H);

      for (let i = 0; i < STREAKS.length; i++) {
        const st = STREAKS[i];
        if (!reducedMotion) st.angle += st.speed;
        const rx = baseRx + st.ring * Math.min(160, W * 0.16);
        const ry = baseRy + st.ring * 120;
        const a0 = st.angle;
        const a1 = st.angle + st.len;

        ctx.beginPath();
        const steps = 6;
        for (let k = 0; k <= steps; k++) {
          const a = a0 + (a1 - a0) * (k / steps);
          const ca = Math.cos(a);
          const sa = Math.sin(a);
          const sx = Math.sign(ca) * Math.pow(Math.abs(ca), 0.72) * rx;
          const sy = Math.sign(sa) * Math.pow(Math.abs(sa), 0.78) * ry;
          if (k === 0) ctx.moveTo(cx + sx, cy + sy);
          else ctx.lineTo(cx + sx, cy + sy);
        }

        const fade = (1 - st.ring * 0.65) * st.alpha * lensStrength;
        ctx.strokeStyle = `rgba(255,255,255,${fade.toFixed(3)})`;
        ctx.lineWidth = st.width;
        ctx.lineCap = 'round';
        ctx.stroke();
      }
    }

    if (!reducedMotion) {
      rafId = requestAnimationFrame(render);
    }
  }

  function startLoop() {
    if (visible && rafId === 0) {
      rafId = requestAnimationFrame(render);
    }
  }

  if (welcomeHero) {
    const mo = new MutationObserver(syncWelcomeState);
    mo.observe(welcomeHero, { attributes: true, attributeFilter: ['style', 'hidden', 'class'] });
  }

  const ro = new ResizeObserver(() => {
    resize();
    if (reducedMotion) render();
  });
  ro.observe(viewport);

  document.addEventListener('visibilitychange', () => {
    visible = document.visibilityState === 'visible';
    if (visible) startLoop();
    else if (rafId !== 0) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
  });

  if (reducedMotion) render();
  else startLoop();
})();
