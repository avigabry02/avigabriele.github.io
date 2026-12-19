document.addEventListener('DOMContentLoaded', () => {
  const root = document.documentElement;
  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* ---------- Theme toggle ---------- */
  const themeBtn = document.getElementById('theme-toggle');
  const setThemeIcon = () => {
    const dark = root.getAttribute('data-theme') === 'dark';
    themeBtn.innerHTML = dark ? '<i class="fa-solid fa-sun"></i>' : '<i class="fa-solid fa-moon"></i>';
  };
  setThemeIcon();
  themeBtn.addEventListener('click', () => {
    const next = root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
    root.setAttribute('data-theme', next);
    localStorage.setItem('theme', next);
    setThemeIcon();
  });

  /* ---------- Mobile menu ---------- */
  const menuBtn = document.getElementById('menu-toggle');
  const navLinks = document.getElementById('nav-links');
  menuBtn.addEventListener('click', () => {
    const open = navLinks.classList.toggle('open');
    menuBtn.setAttribute('aria-expanded', open);
    menuBtn.innerHTML = open ? '<i class="fa-solid fa-xmark"></i>' : '<i class="fa-solid fa-bars"></i>';
  });
  navLinks.querySelectorAll('a').forEach(a => a.addEventListener('click', () => {
    navLinks.classList.remove('open');
    menuBtn.setAttribute('aria-expanded', 'false');
    menuBtn.innerHTML = '<i class="fa-solid fa-bars"></i>';
  }));

  /* ---------- Active nav link ---------- */
  const links = [...navLinks.querySelectorAll('a')];
  const sectionObserver = new IntersectionObserver(entries => {
    entries.forEach(entry => {
      if (!entry.isIntersecting) return;
      links.forEach(l => l.classList.toggle('active', l.getAttribute('href') === '#' + entry.target.id));
    });
  }, { rootMargin: '-45% 0px -50% 0px' });
  document.querySelectorAll('main section[id]').forEach(s => sectionObserver.observe(s));

  /* ---------- Project filter ---------- */
  const filters = document.querySelectorAll('.filter');
  const projects = document.querySelectorAll('.project');
  filters.forEach(btn => btn.addEventListener('click', () => {
    filters.forEach(b => b.classList.toggle('is-active', b === btn));
    const f = btn.dataset.filter;
    projects.forEach(p => p.classList.toggle('is-hidden', f !== 'all' && p.dataset.cat !== f));
  }));

  /* ---------- Videos: play only while visible ---------- */
  const videoObserver = new IntersectionObserver(entries => {
    entries.forEach(entry => {
      const v = entry.target;
      if (entry.isIntersecting && !reduceMotion) v.play().catch(() => {});
      else v.pause();
    });
  }, { threshold: 0.4 });
  document.querySelectorAll('.project-media video, .feature-media video, .clip video').forEach(v => videoObserver.observe(v));

  /* ---------- Lightbox ---------- */
  const lightbox = document.getElementById('lightbox');
  const lbImg = lightbox.querySelector('img');
  const closeLb = () => { lightbox.hidden = true; lbImg.src = ''; };
  document.querySelectorAll('.shot').forEach(shot => shot.addEventListener('click', () => {
    lbImg.src = shot.dataset.full;
    lbImg.alt = shot.querySelector('img').alt;
    lightbox.hidden = false;
  }));
  lightbox.addEventListener('click', closeLb);
  document.addEventListener('keydown', e => { if (e.key === 'Escape' && !lightbox.hidden) closeLb(); });

  /* ---------- Reveal on scroll ---------- */
  const revealTargets = document.querySelectorAll('.section-head, .feature, .arch-wrap, .lon-card, .clip, .tl-item, .project, .edu, .skill-group, .gallery, .contact');
  revealTargets.forEach(el => el.classList.add('reveal'));
  const revealObserver = new IntersectionObserver(entries => {
    entries.forEach(entry => {
      if (entry.isIntersecting) {
        entry.target.classList.add('is-visible');
        revealObserver.unobserve(entry.target);
      }
    });
  }, { threshold: 0.12 });
  revealTargets.forEach(el => revealObserver.observe(el));

  /* ---------- Hero: second-order step response ---------- */
  // y(t) = 1 - e^(-zeta*wn*t) / sqrt(1 - zeta^2) * sin(wd*t + phi)
  const path = document.getElementById('resp-path');
  if (path) {
    const zeta = 0.35, wn = 1.0, T = 16;
    const wd = wn * Math.sqrt(1 - zeta * zeta);
    const phi = Math.acos(zeta);
    const x0 = 60, x1 = 390, yZero = 220, yOne = 80;
    let d = `M40 ${yZero} L${x0} ${yZero}`;
    for (let i = 0; i <= 200; i++) {
      const t = (i / 200) * T;
      const y = 1 - Math.exp(-zeta * wn * t) / Math.sqrt(1 - zeta * zeta) * Math.sin(wd * t + phi);
      const px = x0 + (x1 - x0) * (i / 200);
      const py = yZero - (yZero - yOne) * y;
      d += ` L${px.toFixed(1)} ${py.toFixed(1)}`;
    }
    path.setAttribute('d', d);
    if (!reduceMotion) {
      const len = path.getTotalLength();
      path.style.strokeDasharray = len;
      path.style.strokeDashoffset = len;
      path.getBoundingClientRect();
      path.style.transition = 'stroke-dashoffset 2.4s cubic-bezier(.4,0,.2,1) .3s';
      path.style.strokeDashoffset = '0';
    }
  }
});
