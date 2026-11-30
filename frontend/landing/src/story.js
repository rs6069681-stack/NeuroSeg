// Shared helpers for the landing page: GSAP + Lenis smooth scrolling, device
// checks, and a small mutable state object the 3D brain reads every frame.
import gsap from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';
import Lenis from 'lenis';

gsap.registerPlugin(ScrollTrigger);

// scroll: hero scroll progress; intro: 0..1 camera push-in of the brain;
// scanY / scan: position and strength of the MRI-style light band on the brain.
export const story = { scroll: 0, intro: 1, scanY: 2, scan: 0 };
let lenis = null;

export const isMobile = () => window.innerWidth < 820;
export const reducedMotion = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches;

export function hasWebGL() {
  try {
    const c = document.createElement('canvas');
    return !!(window.WebGLRenderingContext && (c.getContext('webgl2') || c.getContext('webgl')));
  } catch (e) { return false; }
}

export function scrollToId(id) {
  const el = document.getElementById(id);
  if (!el) return;
  if (lenis) lenis.scrollTo(el, { duration: 1.4 });
  else el.scrollIntoView({ behavior: reducedMotion() ? 'auto' : 'smooth' });
}

// Lenis smooth scrolling (synced with ScrollTrigger) and soft hero parallax.
// Nothing here runs when the visitor asks for reduced motion.
export function setupStory() {
  if (reducedMotion()) return () => {};
  lenis = new Lenis({ lerp: 0.1, wheelMultiplier: 0.9 });
  lenis.on('scroll', ScrollTrigger.update);
  window.__nsLenis = lenis; // lets automated demo recordings scroll through Lenis
  const raf = (t) => lenis && lenis.raf(t * 1000);
  gsap.ticker.add(raf);
  gsap.ticker.lagSmoothing(0);
  const hero = { trigger: '#hero', start: 'top top', end: 'bottom top', scrub: true };
  const triggers = [ScrollTrigger.create({ ...hero, onUpdate: (s) => { story.scroll = s.progress; } })];
  const tweens = [
    gsap.to('.hero-copy', { y: -80, opacity: 0.15, ease: 'none', scrollTrigger: hero }),
    gsap.fromTo('.cta-mark', { scale: 0.8, rotate: -12 }, { scale: 1.3, rotate: 18, ease: 'none', scrollTrigger: { trigger: '#cta', start: 'top bottom', end: 'bottom top', scrub: true } }),
    gsap.fromTo('.cta-title', { scale: 0.9 }, { scale: 1, ease: 'none', scrollTrigger: { trigger: '#cta', start: 'top bottom', end: 'center center', scrub: true } }),
    gsap.to('.blob-olive', { y: 120, ease: 'none', scrollTrigger: hero }),
    gsap.to('.blob-terra', { y: -60, ease: 'none', scrollTrigger: hero }),
  ];
  const onResize = () => ScrollTrigger.refresh();
  window.addEventListener('resize', onResize);
  return () => {
    triggers.forEach((t) => t.kill());
    tweens.forEach((t) => { t.scrollTrigger && t.scrollTrigger.kill(); t.kill(); });
    gsap.ticker.remove(raf);
    lenis && lenis.destroy(); lenis = null;
    window.removeEventListener('resize', onResize);
  };
}

// Cinematic camera move for the 3D brain: it pushes in from the distance,
// then an MRI-style light band sweeps over it, and repeats now and then.
export function brainEntrance(delay) {
  if (reducedMotion()) return () => {};
  story.intro = 0; story.scanY = 2; story.scan = 0;
  const tl = gsap.timeline({ delay });
  tl.to(story, { intro: 1, duration: 2.4, ease: 'power3.out' });
  const scan = gsap.timeline({ repeat: -1, repeatDelay: 7 });
  scan.fromTo(story, { scanY: 1.25 }, { scanY: -1.25, duration: 2.4, ease: 'sine.inOut' }, 0)
    .fromTo(story, { scan: 0 }, { scan: 0.9, duration: 0.5, ease: 'sine.out' }, 0)
    .to(story, { scan: 0, duration: 0.6, ease: 'sine.in' }, 1.8);
  tl.add(scan, 1.2);
  return () => { tl.kill(); scan.kill(); };
}

export { gsap, ScrollTrigger };
