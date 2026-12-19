import { useEffect, useRef } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { CSS2DRenderer, CSS2DObject } from 'three/examples/jsm/renderers/CSS2DRenderer.js';

/**
 * Interactive 3D scatter plot (drag to rotate, scroll to zoom). Loaded lazily so three.js is only
 * downloaded when a learner opens a 3D view.
 */
export default function Scatter3D({ points, labels, highlight = [], selected, onSelect, height = 420 }: { points: number[][]; labels: string[]; highlight?: string[]; selected?: string | null; onSelect?: (label: string) => void; height?: number }) {
  const mount = useRef<HTMLDivElement>(null);
  const selectRef = useRef(onSelect);
  selectRef.current = onSelect;

  useEffect(() => {
    const el = mount.current;
    if (!el || points.length === 0) return;
    const width = el.clientWidth || 600;
    const styles = getComputedStyle(document.documentElement);
    const violet = styles.getPropertyValue('--violet').trim() || '#8b5cf6';
    const cyan = styles.getPropertyValue('--cyan').trim() || '#22d3ee';
    const amber = styles.getPropertyValue('--amber').trim() || '#f59e0b';

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(50, width / height, 0.1, 100);
    camera.position.set(2.4, 1.8, 2.6);
    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    } catch {
      el.innerHTML = '<p style="padding:1rem;font-size:0.85rem">WebGL is not available in this browser. Use the 2D view instead.</p>';
      return;
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(width, height);
    el.appendChild(renderer.domElement);
    const labelRenderer = new CSS2DRenderer();
    labelRenderer.setSize(width, height);
    labelRenderer.domElement.style.position = 'absolute';
    labelRenderer.domElement.style.top = '0';
    labelRenderer.domElement.style.pointerEvents = 'none';
    el.appendChild(labelRenderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.autoRotate = !window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    controls.autoRotateSpeed = 0.6;

    // normalize to [-1, 1]
    const maxAbs = Math.max(1e-9, ...points.flat().map(Math.abs));
    const grid = new THREE.GridHelper(2.4, 8, 0x444466, 0x2a2a40);
    grid.position.y = -1.1;
    scene.add(grid);
    scene.add(new THREE.AxesHelper(1.2));

    const geo = new THREE.SphereGeometry(0.035, 16, 16);
    const meshes: THREE.Mesh[] = [];
    points.forEach((p, i) => {
      const lab = labels[i];
      const isSel = lab === selected;
      const isHi = highlight.includes(lab);
      const mat = new THREE.MeshBasicMaterial({ color: isSel ? amber : isHi ? cyan : violet });
      const m = new THREE.Mesh(geo, mat);
      m.position.set(p[0] / maxAbs, (p[1] ?? 0) / maxAbs, (p[2] ?? 0) / maxAbs);
      if (isSel || isHi) m.scale.setScalar(1.6);
      m.userData.label = lab;
      scene.add(m);
      meshes.push(m);
      const div = document.createElement('div');
      div.textContent = lab;
      div.style.font = `${isSel || isHi ? 600 : 400} 11px Inter, sans-serif`;
      div.style.color = isSel ? amber : isHi ? cyan : 'var(--fg)';
      div.style.opacity = isSel || isHi || points.length < 60 ? '1' : '0.6';
      const obj = new CSS2DObject(div);
      obj.position.set(0, 0.07, 0);
      m.add(obj);
    });

    const ray = new THREE.Raycaster();
    const mouse = new THREE.Vector2();
    const onClick = (e: MouseEvent) => {
      const r = renderer.domElement.getBoundingClientRect();
      mouse.x = ((e.clientX - r.left) / r.width) * 2 - 1;
      mouse.y = -((e.clientY - r.top) / r.height) * 2 + 1;
      ray.setFromCamera(mouse, camera);
      const hit = ray.intersectObjects(meshes)[0];
      if (hit) selectRef.current?.(hit.object.userData.label as string);
    };
    renderer.domElement.addEventListener('click', onClick);

    let raf = 0;
    const loop = () => {
      controls.update();
      renderer.render(scene, camera);
      labelRenderer.render(scene, camera);
      raf = requestAnimationFrame(loop);
    };
    loop();

    const ro = new ResizeObserver(() => {
      const w = el.clientWidth || width;
      camera.aspect = w / height;
      camera.updateProjectionMatrix();
      renderer.setSize(w, height);
      labelRenderer.setSize(w, height);
    });
    ro.observe(el);

    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      renderer.domElement.removeEventListener('click', onClick);
      controls.dispose();
      geo.dispose();
      meshes.forEach((m) => (m.material as THREE.Material).dispose());
      renderer.dispose();
      el.innerHTML = '';
    };
  }, [points, labels, highlight, selected, height]);

  return <div ref={mount} className="relative w-full overflow-hidden rounded-xl border border-line bg-card2/40" style={{ height }} aria-label="3D embedding projection. Drag to rotate, scroll to zoom, click a point to select it." role="img" />;
}
