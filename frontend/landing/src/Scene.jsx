// The 3D brain shown in the hero's rounded frame. The canvas only renders while
// it is on screen; without WebGL a real MRI slice is shown instead.
import { useEffect, useMemo, useRef, useState } from 'react';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { brainMaterial, brainstem, cerebellum, hemisphere, makeNoise } from './brain.js';
import { story, isMobile, reducedMotion, hasWebGL } from './story.js';

function Brain({ detail }) {
  const uniforms = useMemo(() => ({ uGlow: { value: 0.4 }, uScanY: { value: 0 }, uScan: { value: 0 } }), []);
  const parts = useMemo(() => {
    const noise = makeNoise(11), warp = makeNoise(29);
    return {
      mat: brainMaterial(uniforms),
      left: hemisphere(-1, detail, noise, warp),
      right: hemisphere(1, detail, noise, warp),
      cereb: cerebellum(Math.round(detail * 0.6), noise),
      stem: brainstem(detail),
    };
  }, [detail, uniforms]);
  const outer = useRef(), inner = useRef();
  const { pointer } = useThree();
  const still = reducedMotion();

  useFrame((state, dt) => {
    const k = 1 - Math.pow(0.004, dt); // frame-rate independent easing
    const g = outer.current;
    // Gentle response to the pointer and to scrolling (parallax).
    g.rotation.y += ((still ? 0 : pointer.x * 0.35) + story.scroll * 0.9 - g.rotation.y) * k;
    g.rotation.x += ((still ? 0 : -pointer.y * 0.12) - g.rotation.x) * k;
    const t = state.clock.elapsedTime;
    // Camera push-in on arrival (story.intro) and a slow zoom as the hero scrolls away.
    const sc = (0.62 + 0.38 * story.intro) * (1 + story.scroll * 0.3);
    g.scale.setScalar(sc);
    uniforms.uScanY.value = story.scanY;
    uniforms.uScan.value = story.scan;
    // Subtle floating movement plus scroll parallax.
    g.position.y += ((still ? 0 : Math.sin(t * 0.7) * 0.05) - story.scroll * 0.25 - g.position.y) * k;
    if (!still) {
      inner.current.rotation.y = -1.4 + Math.sin(t * 0.12) * 0.6 - (1 - story.intro) * 2.2;
      inner.current.rotation.x = 0.12 + Math.sin(t * 0.09) * 0.06;
    }
  });

  return (
    <group ref={outer}>
      <group ref={inner} rotation={[0.12, -1.4, 0]}>
        <mesh geometry={parts.left} material={parts.mat} />
        <mesh geometry={parts.right} material={parts.mat} />
        <mesh geometry={parts.cereb} material={parts.mat} position={[0, -0.47, -0.66]} rotation={[0.25, 0, 0]} />
        <mesh geometry={parts.stem} material={parts.mat} position={[0, -0.66, -0.32]} rotation={[0.35, 0, 0]} />
      </group>
    </group>
  );
}

export default function BrainView({ fallback }) {
  const box = useRef();
  const [active, setActive] = useState(true);
  const [webgl] = useState(hasWebGL);
  const mobile = isMobile();
  const still = reducedMotion();
  useEffect(() => {
    if (!box.current || !('IntersectionObserver' in window)) return;
    const io = new IntersectionObserver(([e]) => setActive(e.isIntersecting), { threshold: 0.01 });
    io.observe(box.current);
    return () => io.disconnect();
  }, []);
  if (!webgl) {
    return <div className="brain-view" ref={box}>{fallback && <img className="brain-fallback" src={fallback} alt="Axial MRI slice of the template brain" />}</div>;
  }
  return (
    <div className="brain-view" ref={box}>
      <Canvas
        dpr={mobile ? [1, 1.4] : [1, 2]}
        camera={{ position: [0, 0.05, 3.55], fov: 40 }}
        gl={{ antialias: true, alpha: true, powerPreference: 'high-performance' }}
        frameloop={still ? 'demand' : active ? 'always' : 'never'}
        eventSource={document.getElementById('root')}
        eventPrefix="client"
      >
        <hemisphereLight args={['#FFFFFF', '#E5D8C6', 0.7]} />
        <ambientLight intensity={0.3} color="#FFF6EC" />
        <directionalLight position={[3, 4, 5]} intensity={1.5} color="#FFFBF5" />
        <directionalLight position={[-4, 1, -4]} intensity={0.8} color="#E9D2C5" />
        <directionalLight position={[-3, -2, 3]} intensity={0.35} color="#D9D8C2" />
        <Brain detail={mobile ? 150 : 300} />
      </Canvas>
    </div>
  );
}
