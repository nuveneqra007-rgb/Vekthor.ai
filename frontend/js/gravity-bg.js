// ==============================================================================
// VEKTHOR AI — VÓRTICE VEKTHOR ORBIT & WELCOME CENTERING CONTROLLER
// Lightweight 60fps 2D Canvas (zero WebGL overhead, pauses off-tab)
// ==============================================================================
(function () {
  const canvas = document.getElementById('gravity-canvas');
  const viewport = document.querySelector('.chat-viewport');
  const welcomeHero = document.getElementById('welcome-hero');
  const inputContainer = document.querySelector('.input-container');
  const chatTextarea = document.getElementById('chat-textarea');

  if (!canvas || !viewport) return;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  let W = 0;
  let H = 0;
  let isWelcome = true;
  let lensStrength = 1;
  let typingBoost = 0;
  let rafId = 0;
  let visible = document.visibilityState === 'visible';

  if (chatTextarea) {
    chatTextarea.addEventListener('input', () => {
      typingBoost = 1;
    });
  }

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

  const STARS = Array.from({ length: 160 }, () => ({
    x: Math.random(),
    y: Math.random(),
    r: 0.5 + Math.random() * 1.3,
    a: 0.14 + Math.random() * 0.48,
    tw: Math.random() * Math.PI * 2,
    sp: 0.008 + Math.random() * 0.015,
  }));

  const STREAKS = Array.from({ length: 165 }, (_, i) => {
    const ring = Math.random();
    return {
      angle: Math.random() * Math.PI * 2,
      ring,
      speed: (0.0036 + (1 - ring) * 0.0052) * (i % 5 === 0 ? -0.7 : 1),
      arcLen: 0.055 + (1 - ring) * 0.14 + Math.random() * 0.05,
      width: 0.7 + (1 - ring) * 1.15,
      alpha: 0.16 + (1 - ring) * 0.52,
      violet: i % 4 === 0,
    };
  });

  function render() {
    rafId = 0;
    if (!visible) return;

    const targetLens = isWelcome ? 1 : 0;
    lensStrength += (targetLens - lensStrength) * 0.08;
    typingBoost *= 0.94;

    ctx.fillStyle = '#030306';
    ctx.fillRect(0, 0, W, H);

    // Subtle bottom violet ambiance in active chat mode
    if (lensStrength < 0.95) {
      const chatGlowAlpha = 0.055 * (1 - lensStrength);
      const bottomGrad = ctx.createRadialGradient(W * 0.5, H, 36, W * 0.5, H, Math.min(540, W * 0.65));
      bottomGrad.addColorStop(0, `rgba(139, 92, 246, ${chatGlowAlpha.toFixed(3)})`);
      bottomGrad.addColorStop(1, 'rgba(3, 3, 6, 0)');
      ctx.fillStyle = bottomGrad;
      ctx.fillRect(0, 0, W, H);
    }

    // Ambient deep-space starfield
    const starDim = 0.36 + lensStrength * 0.64;
    for (let i = 0; i < STARS.length; i++) {
      const s = STARS[i];
      if (!reducedMotion) s.tw += s.sp;
      const alpha = s.a * (0.65 + 0.35 * Math.sin(s.tw)) * starDim;
      ctx.fillStyle = `rgba(255,255,255,${alpha.toFixed(3)})`;
      ctx.beginPath();
      ctx.arc(s.x * W, s.y * H, s.r, 0, Math.PI * 2);
      ctx.fill();
    }

    // Vórtice Vekthor: tilted counter-rotating elliptical vortex around prompt capsule
    if (lensStrength > 0.015) {
      let cx = W * 0.5;
      let cy = H * 0.54;
      let baseRx = Math.min(390, W * 0.44);
      let baseRy = 86;

      if (inputContainer) {
        const vpRect = viewport.getBoundingClientRect();
        const boxRect = inputContainer.getBoundingClientRect();
        if (boxRect.width > 0 && boxRect.height > 0) {
          cx = boxRect.left - vpRect.left + boxRect.width * 0.5;
          cy = boxRect.top - vpRect.top + boxRect.height * 0.5;
          baseRx = Math.max(190, boxRect.width * 0.55);
          baseRy = Math.max(76, boxRect.height * 1.45);
        }
      }

      // Subtle violet-indigo vector aura
      const grad = ctx.createRadialGradient(cx, cy, baseRy * 0.38, cx, cy, baseRx * 1.48);
      grad.addColorStop(0, `rgba(167, 139, 250, ${(0.13 * lensStrength).toFixed(3)})`);
      grad.addColorStop(0.45, `rgba(99, 102, 241, ${(0.045 * lensStrength).toFixed(3)})`);
      grad.addColorStop(1, 'rgba(3, 3, 6, 0)');
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, W, H);

      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(-0.12); // -7 deg Vekthor axis tilt

      const boost = 1 + typingBoost * 1.75;
      for (let i = 0; i < STREAKS.length; i++) {
        const st = STREAKS[i];
        if (!reducedMotion) st.angle += st.speed * boost;

        const rx = baseRx * (0.98 + st.ring * 0.92);
        const ry = baseRy * (1.02 + st.ring * 1.52);
        const steps = 8;

        ctx.beginPath();
        for (let k = 0; k <= steps; k++) {
          const a = st.angle - (st.arcLen * boost * k) / steps;
          const sx = Math.cos(a) * rx;
          const sy = Math.sin(a) * ry;
          if (k === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        }

        const fade = Math.min(0.88, st.alpha * (1 + typingBoost * 0.35)) * lensStrength;
        ctx.strokeStyle = st.violet
          ? `rgba(196, 181, 253, ${fade.toFixed(3)})`
          : `rgba(255, 255, 255, ${fade.toFixed(3)})`;
        ctx.lineWidth = st.width;
        ctx.lineCap = 'round';
        ctx.stroke();
      }

      ctx.restore();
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
