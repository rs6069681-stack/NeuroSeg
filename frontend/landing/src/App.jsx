import { useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion, MotionConfig, useInView, animate } from 'framer-motion';
import BrainView from './Scene.jsx';
import { setupStory, scrollToId, ScrollTrigger, gsap, reducedMotion, brainEntrance } from './story.js';

const D = window.NEUROSEG || {};
const IMG = D.images || {};
const ALGOS = D.algorithms || [];
const EASE = [0.22, 0.7, 0.2, 1];

// Film-style opening: shown once per browser session, never with reduced motion.
const SHOW_INTRO = (() => {
  if (reducedMotion()) return false;
  try { if (sessionStorage.getItem('ns_intro')) return false; sessionStorage.setItem('ns_intro', '1'); } catch (e) { /* storage blocked */ }
  return true;
})();
const T0 = SHOW_INTRO ? 2.3 : 0; // hero animations start as the curtain opens

// Navigate the surrounding Streamlit app (buttons there call st.switch_page),
// after a short fade so leaving the page feels like a transition, not a jump.
export function go(page) {
  const press = () => {
    try {
      const btn = window.parent.document.querySelector(`.st-key-ns_go_${page} button`);
      if (btn) { btn.click(); return; }
    } catch (e) { /* not embedded */ }
    try { window.top.location.href = '/' + page; } catch (e) { window.location.href = '/' + page; }
  };
  if (reducedMotion()) { press(); return; }
  document.body.classList.add('leaving');
  setTimeout(press, 420);
  setTimeout(() => document.body.classList.remove('leaving'), 2500);
}

const reveal = {
  initial: { opacity: 0, y: 28 },
  whileInView: { opacity: 1, y: 0 },
  viewport: { once: true, amount: 0.25 },
  transition: { duration: 1.0, ease: EASE },
};
const later = (d) => ({ ...reveal, transition: { ...reveal.transition, delay: d } });
// Headings rise out of a mask, like a title card. The wrapper is observed,
// not the heading: a fully clipped element never counts as "in view".
const T_HIDE = { opacity: 0, y: 46, clipPath: 'inset(0% 0% 100% 0%)' };
const T_SHOW = { opacity: 1, y: 0, clipPath: 'inset(-20% -5% -25% -5%)' };
function Title({ className = 'display', children }) {
  const ref = useRef();
  const seen = useInView(ref, { once: true, amount: 0.4 });
  return (
    <div ref={ref} className="title-wrap">
      <motion.h2 className={className} initial={T_HIDE} animate={seen ? T_SHOW : T_HIDE} transition={{ duration: 1.25, ease: EASE }}>{children}</motion.h2>
    </div>
  );
}
// Images open with a horizontal wipe while settling from a slight zoom.
function Wipe({ as = 'span', className, children, delay = 0 }) {
  const ref = useRef();
  const seen = useInView(ref, { once: true, amount: 0.3 });
  const Tag = as;
  return (
    <Tag ref={ref} className={`${className} wipe-host`}>
      <motion.span className="wipe-clip" initial={{ clipPath: 'inset(0% 100% 0% 0%)' }} animate={{ clipPath: seen ? 'inset(0% 0% 0% 0%)' : 'inset(0% 100% 0% 0%)' }}
        transition={{ duration: 1.3, delay, ease: [0.77, 0, 0.18, 1] }}>
        <motion.span className="wipe-in" initial={{ scale: 1.25 }} animate={{ scale: seen ? 1 : 1.25 }} transition={{ duration: 1.9, delay, ease: EASE }}>{children}</motion.span>
      </motion.span>
    </Tag>
  );
}

// ---------------------------------------------------------------- Background
// Black field with a faint grid and a few softly twinkling points of light.
function Starfield() {
  const ref = useRef();
  useEffect(() => {
    const c = ref.current, ctx = c.getContext('2d');
    let w = 0, h = 0, raf = 0, stars = [];
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const seed = (n) => { const x = Math.sin(n * 9301 + 49297) * 233280; return x - Math.floor(x); };
    const size = () => {
      w = window.innerWidth; h = window.innerHeight;
      c.width = w * dpr; c.height = h * dpr; c.style.width = w + 'px'; c.style.height = h + 'px';
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      // Many small drifting dots; a few brighter "stars" twinkle among them.
      const n = Math.round((w * h) / 4200);
      stars = Array.from({ length: n }, (_, i) => {
        const ang = seed(i + 501) * 6.283, sp = 0.06 + seed(i + 601) * 0.22;
        return { x: seed(i + 1) * w, y: seed(i + 101) * h, r: 0.45 + seed(i + 201) * (seed(i + 701) > 0.92 ? 1.4 : 0.7),
          p: seed(i + 301) * 6.28, s: 0.4 + seed(i + 401) * 0.9, vx: Math.cos(ang) * sp, vy: Math.sin(ang) * sp - 0.05 };
      });
    };
    let last = 0;
    const draw = (t) => {
      const dt = last ? Math.min(50, t - last) / 16.7 : 1; last = t;
      // Grid drift is driven from here (not a CSS animation) so it follows the page clock.
      const g = ((t * 0.0107) % 96).toFixed(2);
      c.parentNode.style.backgroundPosition = `${g}px ${g}px, ${g}px ${g}px`;
      ctx.clearRect(0, 0, w, h);
      for (const st of stars) {
        st.x += st.vx * dt; st.y += st.vy * dt;
        if (st.x < -4) st.x = w + 4; else if (st.x > w + 4) st.x = -4;
        if (st.y < -4) st.y = h + 4; else if (st.y > h + 4) st.y = -4;
        const a = 0.22 + 0.5 * (0.5 + 0.5 * Math.sin(t * 0.001 * st.s + st.p));
        ctx.fillStyle = `rgba(236,234,229,${a})`;
        ctx.beginPath(); ctx.arc(st.x, st.y, st.r, 0, 6.283); ctx.fill();
      }
      if (!reducedMotion()) raf = requestAnimationFrame(draw);
    };
    size(); raf = requestAnimationFrame(draw);
    window.addEventListener('resize', size);
    return () => { cancelAnimationFrame(raf); window.removeEventListener('resize', size); };
  }, []);
  return <div className="space" aria-hidden><canvas ref={ref} /></div>;
}

// ---------------------------------------------------------------- Opening titles
function Intro({ onDone }) {
  const root = useRef();
  const done = useRef(onDone);
  done.current = onDone;
  useEffect(() => {
    const q = (c) => root.current.querySelectorAll(c);
    const n = { v: 0 };
    const tl = gsap.timeline({ onComplete: () => done.current() });
    tl.fromTo(q('.intro-line'), { scaleX: 0 }, { scaleX: 1, duration: 0.8, ease: 'power3.inOut' })
      .fromTo(q('.intro-word span'), { opacity: 0, y: 18 }, { opacity: 1, y: 0, duration: 0.7, stagger: 0.05, ease: 'power3.out' }, 0.25)
      .fromTo(q('.intro-word'), { letterSpacing: '0.7em' }, { letterSpacing: '0.34em', duration: 1.5, ease: 'power3.out' }, 0.25)
      .fromTo(q('.intro-sub'), { opacity: 0 }, { opacity: 1, duration: 0.6 }, 0.7)
      .to(n, { v: 100, duration: 1.5, ease: 'power2.inOut', onUpdate: () => { const c = q('.intro-count')[0]; if (c) c.textContent = String(Math.round(n.v)).padStart(3, '0'); } }, 0.2)
      .to(q('.intro-center'), { opacity: 0, y: -12, duration: 0.35, ease: 'power2.in' }, 1.8)
      .to(q('.intro-top'), { yPercent: -100, duration: 0.95, ease: 'power4.inOut' }, 2.0)
      .to(q('.intro-bot'), { yPercent: 100, duration: 0.95, ease: 'power4.inOut' }, 2.0);
    return () => tl.kill();
  }, []);
  return (
    <div className="intro" ref={root} aria-hidden>
      <div className="intro-top" /><div className="intro-bot" />
      <div className="intro-center">
        <div className="intro-word">{'NEUROSEG'.split('').map((c, i) => <span key={i}>{c}</span>)}</div>
        <span className="intro-line" />
        <div className="intro-sub">Brain MRI research platform</div>
      </div>
      <div className="intro-count">000</div>
    </div>
  );
}

function Kicker({ n, children, center, light }) {
  return <motion.div className={`kicker${center ? ' center' : ''}${light ? ' light' : ''}`} {...reveal}><span className="kicker-n">{n}</span><span className="kicker-line" />{children}</motion.div>;
}

function Logo() {
  return (
    <svg className="logo" viewBox="0 0 32 32" aria-hidden>
      <circle cx="16" cy="16" r="14.5" />
      <path d="M10 19c-2-1-2-5 .5-6 0-3 3.5-4.5 5.5-2.5 2-2 5.5-.5 5.5 2.5 2.5 1 2.5 5 .5 6 0 2.5-3 3.5-4.5 2-.8.8-2.2.8-3 0-1.5 1.5-4.5.5-4.5-2z" />
      <path d="M16 10.5v11" />
    </svg>
  );
}

// ---------------------------------------------------------------- Navigation
const NAV = [['hero', 'Overview'], ['about', 'About'], ['processing', 'Method'], ['comparison', 'Results'], ['evaluation', 'Evaluation'], ['footer', 'Contact']];
// Which navigation item is active while a section is on screen.
const SECTION_NAV = { hero: 'hero', about: 'about', explore: 'about', processing: 'processing', segmentation: 'processing', comparison: 'comparison', evaluation: 'evaluation', features: 'evaluation', workflow: 'evaluation', cta: 'footer', footer: 'footer' };

function TopBar() {
  const bar = useRef();
  const [solid, setSolid] = useState(false);
  const [active, setActive] = useState('hero');
  const [open, setOpen] = useState(false);
  useEffect(() => {
    const st = ScrollTrigger.create({ start: 0, end: 'max', onUpdate: (s) => { if (bar.current) bar.current.style.transform = `scaleX(${s.progress})`; setSolid(s.scroll() > 40); } });
    const ids = Object.keys(SECTION_NAV);
    const sts = ids.map((id) => document.getElementById(id) && ScrollTrigger.create({
      trigger: `#${id}`, start: 'top 45%', end: 'bottom 45%',
      onToggle: (s) => { if (s.isActive) setActive(SECTION_NAV[id]); },
    })).filter(Boolean);
    return () => { st.kill(); sts.forEach((t) => t.kill()); };
  }, []);
  const jump = (id) => { setOpen(false); scrollToId(id); };
  return (
    <motion.header className={`topbar${solid || open ? ' solid' : ''}`} initial={{ opacity: 0, y: -14 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: T0 + 0.2, duration: 0.9, ease: EASE }}>
      <div className="progress" ref={bar} />
      <button className="brand" onClick={() => jump('hero')} aria-label="NeuroSeg, back to top"><Logo />NeuroSeg</button>
      <nav className="links" aria-label="Sections">
        {NAV.map(([id, label]) => (
          <button key={id} onClick={() => jump(id)} className={active === id ? 'on' : ''} aria-current={active === id ? 'true' : undefined}>
            {label}
            {active === id && <motion.span layoutId="nav-dot" className="nav-line" transition={{ type: 'spring', stiffness: 380, damping: 34 }} />}
          </button>
        ))}
      </nav>
      <button className="btn btn-small try" onClick={() => go('upload')}>Open the app</button>
      <button className={`burger${open ? ' open' : ''}`} onClick={() => setOpen((o) => !o)} aria-label={open ? 'Close menu' : 'Open menu'} aria-expanded={open}><span /><span /></button>
      <AnimatePresence>
        {open && (
          <motion.nav className="mobile-menu" aria-label="Sections" initial={{ opacity: 0, y: -12 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -12 }} transition={{ duration: 0.35, ease: EASE }}>
            {NAV.map(([id, label], i) => (
              <motion.button key={id} onClick={() => jump(id)} className={active === id ? 'on' : ''} initial={{ opacity: 0, x: -10 }} animate={{ opacity: 1, x: 0 }} transition={{ delay: 0.04 * i }}>{label}</motion.button>
            ))}
            <button className="btn" onClick={() => { setOpen(false); go('upload'); }}>Open the app</button>
          </motion.nav>
        )}
      </AnimatePresence>
    </motion.header>
  );
}

// ---------------------------------------------------------------- Hero
const HERO_WORDS = 'Brain MRI segmentation you can inspect, step by step.'.split(' ');
function Hero() {
  return (
    <section id="hero" className="hero">
      <div className="hero-grid">
        <div className="hero-copy">
          <motion.div className="hero-eyebrow" initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: T0 + 0.2, duration: 0.9, ease: EASE }}>
            <b>NeuroSeg</b><span className="dot" />Brain MRI research platform
          </motion.div>
          <h1 className="hero-title" aria-label={HERO_WORDS.join(' ')}>
            {HERO_WORDS.map((w, i) => (
              <span className="w" key={i} aria-hidden><motion.span initial={{ y: '110%' }} animate={{ y: '0%' }}
                transition={{ delay: T0 + 0.35 + i * 0.07, duration: 1.0, ease: EASE }}>{w}</motion.span>{' '}</span>
            ))}
          </h1>
          <motion.p className="hero-sub" initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: T0 + 1.0, duration: 1.0, ease: EASE }}>
            NeuroSeg finds and measures candidate regions in brain MRI using four classical image-processing
            methods, with an optional U-Net for comparison. Every step, parameter and result stays visible,
            and nothing leaves your computer.
          </motion.p>
          <motion.div className="hero-actions" initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: T0 + 1.2, duration: 1, ease: EASE }}>
            <button className="btn" onClick={() => go('upload')}>Open the app <span className="arr" aria-hidden>→</span></button>
            <button className="btn btn-ghost" onClick={() => scrollToId('processing')}>See the method</button>
          </motion.div>
        </div>
        <motion.div className="hero-visual" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: T0 + 0.1, duration: 1.6, ease: EASE }}>
          <div className="hero-halo" aria-hidden />
          <BrainView fallback={IMG.axial_2} />
          <motion.figure className="hero-figs" initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: T0 + 1.6, duration: 1, ease: EASE }}>
            <figcaption>Fig. 1 · Model brain and three planes of the MNI152 T1 template, loaded with NeuroSeg's NIfTI reader.</figcaption>
            <div className="hero-fig-row">
              {[['Axial', IMG.axial_3], ['Sagittal', IMG.sagittal], ['Coronal', IMG.coronal]].map(([t, src]) => (
                <button key={t} className="hero-fig" onClick={() => scrollToId('explore')}>{src && <img src={src} alt={`${t} MRI view`} />}<span>{t}</span></button>
              ))}
            </div>
          </motion.figure>
        </motion.div>
      </div>
      <motion.div className="stats" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: T0 + 1.5, duration: 1.2 }}>
        <div className="stat"><b>{ALGOS.length || 4}</b><span>classical segmentation methods, compared on identical input</span></div>
        <div className="stat"><b>{D.unet ? D.unet.reported_dice.toFixed(3) : '–'}<sup>*</sup></b><span>Dice of the optional U-Net on 20 held-out LGG patients</span></div>
        <div className="stat"><b>{D.tests || '78'}</b><span>automated tests covering the full pipeline</span></div>
        <div className="stat"><b>Local</b><span>runs on your own computer; no upload to any server</span></div>
      </motion.div>
    </section>
  );
}

// ---------------------------------------------------------------- About
const PILLARS = [
  [<svg viewBox="0 0 24 24" key="s"><path d="M9 3h6M10 3v6l-5 9a2 2 0 0 0 1.8 3h10.4A2 2 0 0 0 19 18l-5-9V3" /><path d="M7.5 15h9" /></svg>,
    'Scientific Research', 'Well-documented classical methods (filters, thresholds, watershed, morphology) with every parameter visible and recorded in the report.'],
  [<svg viewBox="0 0 24 24" key="h"><path d="M12 20s-7-4.4-7-10a4 4 0 0 1 7-2.6A4 4 0 0 1 19 10c0 5.6-7 10-7 10z" /></svg>,
    'Human-Centred Technology', 'Built for a person to review. NeuroSeg marks candidate regions for an expert to look at; it never makes a diagnosis.'],
  [<svg viewBox="0 0 24 24" key="t"><path d="M12 3l7 3v5c0 4.5-3 8.2-7 10-4-1.8-7-5.5-7-10V6z" /><path d="M9 12l2 2 4-4" /></svg>,
    'Trusted and Reliable', 'Deterministic: the same image and settings always give the same result. Accuracy is reported only against an expert reference mask, and 73 automated tests check the pipeline.'],
];
function About() {
  return (
    <section id="about" className="section">
      <div className="wrap about-head">
        <div>
          <Kicker n="01">About NeuroSeg</Kicker>
          <Title className="display">Innovation for a <em>Healthier Tomorrow</em></Title>
        </div>
        <motion.p className="lead" {...later(0.1)}>
          NeuroSeg analyses brain MRI slices with classical image processing. It finds <b>candidate regions</b>,
          measures them and, when an expert reference mask is available, scores the result. It is an academic
          research prototype: four classical methods do the main work, and an optional U-Net neural network,
          trained on a public MRI dataset, can be compared against them.
        </motion.p>
      </div>
      <div className="wrap pillars">
        {PILLARS.map(([icon, t, d], i) => (
          <motion.article key={t} className="pillar card" {...later(0.12 * i)}>
            <span className="pillar-icon">{icon}</span>
            <h3>{t}</h3><p>{d}</p>
          </motion.article>
        ))}
      </div>
    </section>
  );
}

// ---------------------------------------------------------------- Explore
function Explore() {
  const layers = [0, 1, 2, 3, 4, 5].map((i) => IMG[`axial_${i}`]).filter(Boolean);
  const [view, setView] = useState('axial');
  const [idx, setIdx] = useState(2);
  const [touched, setTouched] = useState(false);
  const box = useRef();
  const inView = useInView(box, { amount: 0.4 });
  // Gentle auto-play through the axial layers until the visitor takes over.
  useEffect(() => {
    if (!inView || touched || reducedMotion() || view !== 'axial') return;
    const t = setInterval(() => setIdx((i) => (i + 1) % layers.length), 1700);
    return () => clearInterval(t);
  }, [inView, touched, view, layers.length]);
  const pick = (v, i) => { setTouched(true); setView(v); if (i !== undefined) setIdx(i); };
  const main = view === 'axial' ? layers[idx] : IMG[view];
  const label = view === 'axial' ? `Axial layer ${idx + 1} of ${layers.length}` : view === 'sagittal' ? 'Sagittal view' : 'Coronal view';
  return (
    <section id="explore" className="section band" ref={box}>
      <div className="wrap explore-grid">
        <div className="explore-copy">
          <Kicker n="02">Explore the brain</Kicker>
          <Title className="display">Travel through the brain, <em>one layer</em> at a time.</Title>
          <motion.p className="lead" {...later(0.1)}>NeuroSeg reads 3D NIfTI volumes and lets you choose the axis and the slice; a volume is never flattened into one picture.</motion.p>
          <motion.div className="slice-nav" {...later(0.2)}>
            <div className="small-label">Axial layer, bottom to top</div>
            <div className="slice-pills" role="tablist">
              {layers.map((_, i) => (
                <button key={i} role="tab" aria-selected={view === 'axial' && i === idx} className={view === 'axial' && i === idx ? 'on' : ''} onClick={() => pick('axial', i)}>{i + 1}</button>
              ))}
            </div>
            <input className="slice-range" type="range" min="0" max={layers.length - 1} value={idx} aria-label="Axial layer"
              onChange={(e) => pick('axial', Number(e.target.value))} />
          </motion.div>
        </div>
        <motion.div className="viewer" {...later(0.1)}>
          <div className="viewer-main">
            <AnimatePresence mode="popLayout" initial={false}>
              <motion.img key={main} src={main} alt={label} initial={{ opacity: 0, scale: 1.04 }} animate={{ opacity: 1, scale: 1 }} exit={{ opacity: 0 }} transition={{ duration: 0.8, ease: EASE }} />
            </AnimatePresence>
            <div className="viewer-foot"><span>{label}</span><span>T1 · MNI152 template</span></div>
          </div>
          <div className="view-cards">
            {[['axial', 'Axial', layers[idx]], ['sagittal', 'Sagittal', IMG.sagittal], ['coronal', 'Coronal', IMG.coronal]].map(([v, t, src]) => (
              <button key={v} className={`view-card${view === v ? ' on' : ''}`} onClick={() => pick(v)} aria-pressed={view === v}>
                <span className="vc-img">{src && <img src={src} alt="" />}{v === 'sagittal' && <span className="vc-line" style={{ top: `${78 - (idx / (layers.length - 1)) * 56}%` }} />}</span>
                <span className="vc-t">{t}</span>
              </button>
            ))}
          </div>
        </motion.div>
      </div>
      <p className="caption">Slices of the MNI ICBM152 template, an averaged atlas brain (not a patient), loaded with NeuroSeg's own NIfTI reader. On the sagittal card, the line marks the current axial layer.</p>
    </section>
  );
}

// ---------------------------------------------------------------- Image processing
const STAGES = [
  ['Noise reduction', 'A median filter removes salt-and-pepper specks while keeping edges sharp.', 'proc_0_input', 'step_median'],
  ['Filtering', 'Gaussian smoothing suppresses the remaining fine grain.', 'step_median', 'step_gaussian'],
  ['Contrast adjustment', 'A percentile contrast stretch uses the full intensity range.', 'step_gaussian', 'step_stretch'],
  ['Image enhancement', 'CLAHE raises local contrast so tissue boundaries are easier to separate.', 'step_stretch', 'step_clahe'],
  ['Image preparation', 'The computed brain mask (outlined) is applied and intensities are rescaled inside it.', 'proc_3_stripped', 'proc_4_prepared'],
];
function CompareSlider({ before, after, labels, stage }) {
  const [pos, setPos] = useState(50);
  const box = useRef();
  const inView = useInView(box, { once: false, amount: 0.5 });
  // Sweep the handle once whenever the stage changes, to show what changed.
  useEffect(() => {
    if (!inView || reducedMotion()) { setPos(50); return; }
    const c = animate(8, 50, { duration: 1.6, ease: EASE, onUpdate: setPos });
    return () => c.stop();
  }, [stage, inView]);
  const fromPointer = (e) => {
    const r = box.current.getBoundingClientRect();
    setPos(Math.max(0, Math.min(100, ((e.clientX - r.left) / r.width) * 100)));
  };
  return (
    <div className="compare-img" ref={box}
      onPointerDown={(e) => { e.currentTarget.setPointerCapture(e.pointerId); fromPointer(e); }}
      onPointerMove={(e) => { if (e.buttons) fromPointer(e); }}>
      {before && <img src={before} alt="Before this processing step" draggable="false" />}
      {after && <img src={after} alt="After this processing step" className="top" draggable="false" style={{ clipPath: `inset(0 0 0 ${pos}%)` }} />}
      <div className="handle" style={{ left: `${pos}%` }}><span aria-hidden>‹ ›</span></div>
      <span className="tag tag-l">{labels[0]}</span><span className="tag tag-r">{labels[1]}</span>
      <input className="compare-range" type="range" min="0" max="100" value={Math.round(pos)} onChange={(e) => setPos(Number(e.target.value))} aria-label="Before and after comparison" />
    </div>
  );
}
function Processing() {
  const [stage, setStage] = useState(0);
  const [, , before, after] = STAGES[stage];
  return (
    <section id="processing" className="section">
      <div className="wrap split">
        <div>
          <Kicker n="03">Image processing</Kicker>
          <Title className="display">Cleaning the signal <em>before</em> anything is segmented.</Title>
          <ol className="stages">
            {STAGES.map(([t, d], i) => (
              <motion.li key={t} {...later(0.06 * i)}>
                <button className={i === stage ? 'on' : ''} onClick={() => setStage(i)} aria-pressed={i === stage}>
                  <span className="stage-n">{String(i + 1).padStart(2, '0')}</span>
                  <span><span className="stage-t">{t}</span><span className="stage-d">{d}</span></span>
                </button>
              </motion.li>
            ))}
          </ol>
        </div>
        <motion.figure className="compare card" {...later(0.1)}>
          <CompareSlider before={IMG[before]} after={IMG[after]} labels={['Before', 'After']} stage={stage} />
          <div className="compare-foot"><b>{STAGES[stage][0]}</b><span>Drag the handle to compare</span></div>
          <figcaption className="caption left">Real NeuroSeg outputs on an MNI152 template slice, one step at a time. Noise was added to the input to demonstrate filtering.</figcaption>
        </motion.figure>
      </div>
    </section>
  );
}

// ---------------------------------------------------------------- Segmentation
function Segmentation() {
  const steps = [
    ['Original MRI', 'seg_input', 'Synthetic test image with one bright region.'],
    ['Processed image', 'seg_pre', 'After NeuroSeg preprocessing and brain-region extraction.'],
    ['Candidate region', 'seg_highlight', 'Otsu threshold, refined by morphology, highlighted.'],
    ['Visual comparison', 'seg_compare', 'Against the known true mask.'],
  ];
  return (
    <section id="segmentation" className="section band">
      <div className="center-head">
        <Kicker n="04" center>Segmentation</Kicker>
        <Title className="display center">From pixels to a <em>candidate region.</em></Title>
        <motion.p className="lead center" {...later(0.1)}>One real run of NeuroSeg's pipeline, shown stage by stage. The highlighted area is a candidate region for review, not a diagnosis.</motion.p>
      </div>
      <div className="wrap seg-flow">
        {steps.map(([t, img, d], i) => (
          <motion.figure key={t} className="seg-step" {...later(0.15 * i)}>
            <Wipe as="div" className="seg-img" delay={0.15 * i}>{IMG[img] && <img src={IMG[img]} alt={t} />}</Wipe>
            <figcaption><span className="seg-n">0{i + 1}</span><b>{t}</b><small>{d}</small></figcaption>
            {i < steps.length - 1 && <span className="seg-arrow" aria-hidden>→</span>}
          </motion.figure>
        ))}
      </div>
      <div className="wrap seg-legend">
        <span><i style={{ background: '#A8B8A0' }} />Found (true positive)</span>
        <span><i style={{ background: '#C58F78' }} />Extra (false positive)</span>
        <span><i style={{ background: '#5A6446' }} />Missed (false negative)</span>
        <button className="btn btn-ghost btn-small" onClick={() => go('segmentation')}>Run it on your own scan →</button>
      </div>
      <p className="caption">Images produced by scripts/make_landing_assets.py with NeuroSeg's own pipeline on its synthetic test phantom. Not patient data, not research results.</p>
    </section>
  );
}

// ---------------------------------------------------------------- Algorithm comparison
function Bar({ value, delay }) {
  // Observe the track, not the fill: a fill scaled to zero has no area to intersect.
  const track = useRef();
  const seen = useInView(track, { once: true, amount: 0.6 });
  return (
    <span className="bar" ref={track}><motion.span initial={{ scaleX: 0 }} animate={{ scaleX: seen ? value ?? 0 : 0 }}
      transition={{ duration: 1.3, delay, ease: EASE }} /></span>
  );
}
function Comparison() {
  const [hover, setHover] = useState(Math.max(0, ALGOS.findIndex((a) => a.key === 'otsu')));
  return (
    <section id="comparison" className="section">
      <div className="wrap split cmp">
        <div>
          <Kicker n="05">Algorithm comparison</Kicker>
          <Title className="display">Four algorithms. One image. <em>Different answers.</em></Title>
          <motion.p className="lead" {...later(0.1)}>Every algorithm receives the identical preprocessed image and brain region, so each difference comes from the algorithm alone.</motion.p>
          <motion.div className="cmp-chart card" {...later(0.15)}>
            <div className="cmp-head"><span>Algorithm</span><span>Dice</span><span>IoU</span><span>Regions</span></div>
            {ALGOS.map((a, i) => (
              <div key={a.key} className={`cmp-row${i === hover ? ' on' : ''}`} onMouseEnter={() => setHover(i)}>
                <span className="cmp-name"><i className="swatch" style={{ background: a.color }} />{a.label}</span>
                <span className="cmp-val"><Bar value={a.dice} delay={0.1 * i} /><b>{a.dice?.toFixed(3) ?? 'n/a'}</b></span>
                <span className="cmp-val"><Bar value={a.iou} delay={0.1 * i + 0.1} /><b>{a.iou?.toFixed(3) ?? 'n/a'}</b></span>
                <span className="cmp-reg">{a.regions}</span>
              </div>
            ))}
          </motion.div>
        </div>
        <motion.div className="cmp-grid" {...later(0.1)}>
          {ALGOS.map((a, i) => (
            <button key={a.key} className={`cmp-card${i === hover ? ' on' : ''}`} onMouseEnter={() => setHover(i)} onFocus={() => setHover(i)} onClick={() => go('algorithm_comparison')}>
              <Wipe className="cmp-img" delay={0.1 * i}>{IMG[`seg_${a.key}`] && <img src={IMG[`seg_${a.key}`]} alt={`${a.label} output`} />}</Wipe>
              <span className="cmp-label"><i className="swatch" style={{ background: a.color }} />{a.label}</span>
              <small>{a.area_px != null ? `${a.area_px.toLocaleString()} px candidate area` : ''}{D.true_area_px ? ` · true ${D.true_area_px.toLocaleString()} px` : ''}</small>
            </button>
          ))}
        </motion.div>
      </div>
      <p className="caption">Values computed by NeuroSeg with default settings on its synthetic test phantom, whose true mask is known. They show how the comparison works and are not research results. The optional AI (U-Net) is not shown here: it was trained on real LGG MRI slices, not on this synthetic image.</p>
      <AiCard />
    </section>
  );
}

// ---------------------------------------------------------------- AI model card
function AiCard() {
  const ai = D.unet;
  if (!ai) return null;
  return (
    <motion.div className="wrap ai-card" {...reveal}>
      <div className="ai-ring">
        <Ring value={ai.reported_dice} />
        <div className="ai-v"><CountUp value={ai.reported_dice} /></div>
        <div className="ai-l">Dice · LGG</div>
      </div>
      <div className="ai-copy">
        <div className="ai-tag">Optional · {ai.label}</div>
        <h3>A neural network, measured honestly.</h3>
        <p>{ai.note}</p>
        <button className="btn btn-light btn-small" onClick={() => go('segmentation')}>Try the U-Net <span aria-hidden>→</span></button>
      </div>
    </motion.div>
  );
}

// ---------------------------------------------------------------- Research evaluation
function CountUp({ value }) {
  const ref = useRef();
  const inView = useInView(ref, { once: true, amount: 0.6 });
  useEffect(() => {
    if (!ref.current) return;
    if (value === null || value === undefined) { ref.current.textContent = 'undefined'; return; }
    if (!inView || reducedMotion()) { ref.current.textContent = inView ? value.toFixed(3) : '0.000'; return; }
    const c = animate(0, value, { duration: 1.4, ease: EASE, onUpdate: (v) => { if (ref.current) ref.current.textContent = v.toFixed(3); } });
    return () => c.stop();
  }, [inView, value]);
  return <span ref={ref}>0.000</span>;
}
function Ring({ value }) {
  const r = 30, c = 2 * Math.PI * r, v = value ?? 0;
  return (
    <svg className="ring" viewBox="0 0 72 72" aria-hidden>
      <circle cx="36" cy="36" r={r} className="ring-bg" />
      <motion.circle cx="36" cy="36" r={r} className="ring-fg" strokeDasharray={c}
        initial={{ strokeDashoffset: c }} whileInView={{ strokeDashoffset: c * (1 - v) }} viewport={{ once: false, amount: 0.6 }}
        transition={{ duration: 1.4, ease: EASE }} />
    </svg>
  );
}
const METRICS = [
  ['dice', 'Dice Score', '2 · |A ∩ B| / (|A| + |B|)', 'Overlap between the candidate mask A and the reference mask B.'],
  ['iou', 'IoU', '|A ∩ B| / |A ∪ B|', 'Intersection over union; stricter than Dice for partial overlap.'],
  ['sensitivity', 'Sensitivity', 'TP / (TP + FN)', 'Share of reference pixels that were found.'],
  ['specificity', 'Specificity', 'TN / (TN + FP)', 'Share of non-lesion brain pixels correctly left out.'],
];
function Evaluation() {
  const [sel, setSel] = useState(Math.max(0, ALGOS.findIndex((a) => a.key === 'otsu')));
  const a = ALGOS[sel] || {};
  const venn = useRef(), wrap = useRef();
  useEffect(() => {
    if (reducedMotion() || !venn.current) return;
    const tw = gsap.fromTo(venn.current.querySelector('.pred'), { attr: { cx: 30 } }, { attr: { cx: 54 }, ease: 'none', scrollTrigger: { trigger: wrap.current, start: 'top 75%', end: 'center 50%', scrub: true } });
    return () => { tw.scrollTrigger && tw.scrollTrigger.kill(); tw.kill(); };
  }, []);
  return (
    <section id="evaluation" className="section band" ref={wrap}>
      <div className="wrap eval-head">
        <div>
          <Kicker n="06">Research evaluation</Kicker>
          <Title className="display">Measured against an <em>expert reference.</em></Title>
          <motion.p className="lead" {...later(0.1)}>
            Accuracy is only computed when an expert-provided reference mask is uploaded for the same image.
            Without one, NeuroSeg reports that accuracy cannot be calculated. It makes no claim of clinical accuracy.
          </motion.p>
        </div>
        <motion.svg ref={venn} className="venn" viewBox="0 0 100 60" {...reveal} aria-label="Overlap of candidate mask and reference mask">
          <circle cx="58" cy="30" r="20" className="ref" />
          <circle cx="54" cy="30" r="20" className="pred" />
          <text x="18" y="57">A · candidate</text><text x="64" y="57">B · reference</text>
        </motion.svg>
      </div>
      <div className="algo-tabs" role="tablist">
        {ALGOS.map((x, i) => (
          <button key={x.key} role="tab" aria-selected={i === sel} className={i === sel ? 'on' : ''} onClick={() => setSel(i)}>
            {i === sel && <motion.span layoutId="tab-pill" className="tab-pill" transition={{ type: 'spring', stiffness: 380, damping: 34 }} />}
            <span className="tab-t"><i className="swatch" style={{ background: x.color }} />{x.label}</span>
          </button>
        ))}
      </div>
      <motion.div className="wrap metrics card" {...reveal}>
        {METRICS.map(([k, name, formula, desc]) => (
          <div key={k} className="metric">
            <Ring value={a[k]} />
            <div className="metric-v"><CountUp key={`${sel}-${k}`} value={a[k]} /></div>
            <div className="metric-n">{name}</div>
            <div className="metric-f">{formula}</div>
            <div className="metric-d">{desc}</div>
          </div>
        ))}
      </motion.div>
      <p className="caption">Example values computed by NeuroSeg for {a.label || 'each algorithm'} on the synthetic test phantom against its known mask. Not research results.</p>
    </section>
  );
}

// ---------------------------------------------------------------- Features
const FEATURES = [
  ['3D Brain Visualisation', 'Browse NIfTI volumes slice by slice along any axis; the brain on this page is an interactive 3D model.', 'upload', 'coronal'],
  ['Multiple Algorithms', 'Global, adaptive, Otsu, watershed and an optional AI (U-Net), compared on the identical input.', 'algorithm_comparison', 'seg_adaptive'],
  ['Detailed Analytics', 'Area, perimeter, centroid, bounding box, circularity, solidity and contrast for every region.', 'region_analysis', 'seg_watershed'],
  ['MRI Image Processing', 'Median, Gaussian, contrast stretch, CLAHE and brain extraction with a live preview.', 'preprocessing', 'step_clahe'],
  ['Interactive Dashboard', 'Saved analyses, PDF reports and history in one place, stored locally in SQLite.', 'dashboard', 'axial_3'],
  ['Research Evaluation', 'Dice, IoU, sensitivity and specificity against an expert reference mask.', 'research_evaluation', 'seg_compare'],
];
function Features() {
  return (
    <section id="features" className="section">
      <div className="center-head">
        <Kicker n="07" center>Features</Kicker>
        <Title className="display center">Instruments for <em>brain MRI research.</em></Title>
      </div>
      <div className="wrap feature-grid">
        {FEATURES.map(([t, d, page, img], i) => (
          <motion.button key={t} className="feature card" onClick={() => go(page)} {...later(0.08 * i)}>
            <Wipe className="f-img" delay={0.08 * i}>{IMG[img] && <img src={IMG[img]} alt="" />}</Wipe>
            <span className="f-body"><span className="f-n">0{i + 1}</span><span className="f-t">{t}</span><span className="f-d">{d}</span><span className="f-go">Open <span aria-hidden>→</span></span></span>
          </motion.button>
        ))}
      </div>
    </section>
  );
}

// ---------------------------------------------------------------- Workflow
const STEP_ICONS = [
  ['M12 8h40v48H12z', 'M32 42V22M24 30l8-8 8 8'],
  ['M14 18h36M14 32h36M14 46h36', 'M19 18a5 5 0 1 0 10 0a5 5 0 1 0 -10 0M35 32a5 5 0 1 0 10 0a5 5 0 1 0 -10 0'],
  ['M20 40c-6-2-7-11-1-14 0-7 9-10 13-5 4-5 14-2 13 5 6 3 5 12-1 14 1 6-7 9-11 5-4 4-12 1-13-5z', 'M32 28a6 6 0 1 0 12 0a6 6 0 1 0 -12 0'],
  ['M10 50h44', 'M16 50V34M28 50V22M40 50V30M52 50V16'],
  ['M18 8h20l12 12v36H18z', 'M32 30v16M25 39l7 7 7-7'],
];
const STEPS = [
  ['Upload MRI Scan', 'PNG, JPG, TIFF or NIfTI'],
  ['Process Image', 'Filters, contrast, brain region'],
  ['Segment Regions', 'Classical methods or U-Net'],
  ['Analyse Results', 'Measurements and comparison'],
  ['Download Report', 'PDF with images and limits'],
];
function Workflow() {
  return (
    <section id="workflow" className="section band">
      <div className="center-head">
        <Kicker n="08" center>Five-step workflow</Kicker>
        <Title className="display center">From a raw scan to a <em>research report.</em></Title>
      </div>
      <div className="wrap flow">
        <svg className="flow-line" viewBox="0 0 1000 10" preserveAspectRatio="none" aria-hidden>
          <line x1="0" y1="5" x2="1000" y2="5" className="fl-bg" />
          <motion.line x1="0" y1="5" x2="1000" y2="5" className="fl-fg" initial={{ pathLength: 0 }} whileInView={{ pathLength: 1 }} viewport={{ once: true, amount: 0.5 }} transition={{ duration: 2.2, ease: EASE }} />
        </svg>
        {STEPS.map(([t, d], i) => (
          <motion.div key={t} className="flow-step" {...later(0.25 * i)}>
            <span className="flow-icon">
              <svg viewBox="0 0 64 64" aria-hidden>
                {STEP_ICONS[i].map((p, j) => (
                  <motion.path key={j} d={p} initial={{ pathLength: 0 }} whileInView={{ pathLength: 1 }} viewport={{ once: true, amount: 0.6 }} transition={{ duration: 1.4, delay: 0.3 + 0.25 * i + 0.2 * j, ease: EASE }} />
                ))}
              </svg>
            </span>
            <span className="flow-n">0{i + 1}</span>
            <span className="flow-t">{t}</span>
            <span className="flow-d">{d}</span>
          </motion.div>
        ))}
      </div>
    </section>
  );
}

// ---------------------------------------------------------------- CTA + footer (Deep Forest)
function Closing() {
  const pages = [['Home Dashboard', 'dashboard'], ['MRI Upload', 'upload'], ['Segmentation', 'segmentation'], ['Research Evaluation', 'research_evaluation'], ['Report Generation', 'report_generation'], ['Analysis History', 'history']];
  return (
    <div className="forest">
      <section id="cta" className="cta">
        {IMG.sagittal && <img className="cta-mark" src={IMG.sagittal} alt="" aria-hidden />}
        <motion.div className="cta-inner" {...reveal}>
          <Kicker n="09" center light>Begin</Kicker>
          <h2 className="display cta-title">Join the Journey of <em>Neuroscience Innovation</em></h2>
          <p className="cta-sub">Explore. Research. Make a Difference.</p>
          <button className="btn btn-light btn-big" onClick={() => go('dashboard')}>Get Started <span className="arr" aria-hidden>→</span></button>
        </motion.div>
      </section>
      <footer id="footer" className="footer">
        <div className="footer-grid">
          <div>
            <div className="brand big"><Logo />NeuroSeg</div>
            <p>Brain tumour candidate-region detection and segmentation using traditional image processing.</p>
          </div>
          <div>
            <div className="foot-h">Navigate</div>
            {pages.map(([l, p]) => <button key={p} onClick={() => go(p)}>{l}</button>)}
          </div>
          <div>
            <div className="foot-h">Project</div>
            <p>B.Tech CSE research project. Python, NumPy, OpenCV, scikit-image, NiBabel, Streamlit and, for the optional U-Net, PyTorch. Runs entirely on your computer.</p>
            <p className="small">MRI visuals: MNI ICBM152 2009 template © McConnell Brain Imaging Centre, Montreal Neurological Institute, McGill University. Fonts: Cormorant Garamond and Inter (SIL Open Font License).</p>
          </div>
        </div>
        <div className="disclaimer">{D.disclaimer || 'Academic research prototype. Not a medical device. Not for diagnosis or clinical decisions.'}</div>
      </footer>
    </div>
  );
}

export default function App() {
  const [intro, setIntro] = useState(SHOW_INTRO);
  useEffect(() => {
    const cleanup = setupStory();
    const stopBrain = brainEntrance(Math.max(0, T0 - 0.4));
    const t = setTimeout(() => ScrollTrigger.refresh(), 600);
    return () => { cleanup(); stopBrain(); clearTimeout(t); };
  }, []);
  return (
    <MotionConfig reducedMotion="user">
      <div className="page-fade" aria-hidden />
      {intro && <Intro onDone={() => setIntro(false)} />}
      <Starfield />
      <TopBar />
      <main>
        <Hero /><About /><Explore /><Processing /><Segmentation /><Comparison /><Evaluation /><Features /><Workflow />
      </main>
      <Closing />
    </MotionConfig>
  );
}
