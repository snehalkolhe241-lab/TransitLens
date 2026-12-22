import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { prefersReducedMotion } from "./format.js";

const NOISE = /* glsl */ `
  float hash(vec3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
  float noise(vec3 x) {
    vec3 i = floor(x); vec3 f = fract(x); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(hash(i), hash(i + vec3(1,0,0)), f.x), mix(hash(i + vec3(0,1,0)), hash(i + vec3(1,1,0)), f.x), f.y),
               mix(mix(hash(i + vec3(0,0,1)), hash(i + vec3(1,0,1)), f.x), mix(hash(i + vec3(0,1,1)), hash(i + vec3(1,1,1)), f.x), f.y), f.z);
  }
  float fbm(vec3 p) { float v = 0.0; float a = 0.5; for (int i = 0; i < 5; i++) { v += a * noise(p); p *= 2.03; a *= 0.5; } return v; }
`;

const HOME_ELEVATION = 0.16; // observer's line of sight sits just above the orbital plane
const ORBIT_ELEVATION = 1.12;
const MIN_BODY = 0.11; // drawn body radius as a fraction of the star's, so the silhouette stays legible
const DEMO_DIP = 0.22; // peak dimming shown on the star in the demo; the real dip is a few hundred ppm
const MAX_IMPACT = 0.9; // keeps the illustrative geometry a true transit

const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
const wrap = (x) => Math.atan2(Math.sin(x), Math.cos(x));
const smooth = (a, b, x) => {
  const t = clamp((x - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
};
const easeInOut = (t) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);
const easeOut = (t) => 1 - (1 - t) ** 3;

/** Area of the intersection of two discs (radii R, r; centres d apart). */
function overlapArea(R, r, d) {
  if (d >= R + r) return 0;
  if (d <= Math.abs(R - r)) return Math.PI * Math.min(R, r) ** 2;
  const a = R * R * Math.acos((d * d + R * R - r * r) / (2 * d * R));
  const b = r * r * Math.acos((d * d + r * r - R * R) / (2 * d * r));
  const c = 0.5 * Math.sqrt((-d + R + r) * (d + R - r) * (d - R + r) * (d + R + r));
  return a + b - c;
}

/** Approximate blackbody colour for a stellar effective temperature, softened toward white. */
function starColor(teff) {
  const t = clamp(teff || 5600, 2800, 12000) / 100;
  const r = t <= 66 ? 255 : 329.7 * (t - 60) ** -0.1332;
  const g = t <= 66 ? 99.47 * Math.log(t) - 161.1 : 288.1 * (t - 60) ** -0.0755;
  const b = t >= 66 ? 255 : t <= 19 ? 0 : 138.5 * Math.log(t - 10) - 305.0;
  const c = new THREE.Color(...[r, g, b].map((v) => clamp(v, 0, 255) / 255));
  return c.lerp(new THREE.Color(1, 0.93, 0.82), 0.18);
}

const PLANET_LOOKS = [
  { above: 1000, base: "#5a2f18", band: "#a8622c", atmo: "#ffad66" },
  { above: 500, base: "#7c5c40", band: "#b89068", atmo: "#f0c89a" },
  { above: 250, base: "#4f7088", band: "#9cc0d4", atmo: "#a8d4f2" },
  { above: -Infinity, base: "#4f4a66", band: "#8a80a8", atmo: "#b6a8e6" },
];

/** Everything about the drawn system that comes from data, and what is only illustrative. */
export function systemFor(row) {
  const radius = 0.95 * clamp(row.sradius ?? 1, 0.3, 4) ** 0.35;
  const depthPpm = row.depth_tce ?? row.depth * 1e6;
  const ratio = clamp(Math.sqrt(Math.max(depthPpm, 1) / 1e6), 0.005, 0.5);
  const drawn = Math.max(ratio, MIN_BODY);
  const orbit = 2.7 + 1.5 * Math.log10(1 + row.period);
  const impact = clamp(row.impact ?? 0.3, 0, MAX_IMPACT);
  const look = PLANET_LOOKS.find((l) => (row.eqt ?? 0) > l.above);
  return {
    kind: row.label === "NTP" ? "none" : row.label === "AFP" ? "occulter" : "planet",
    color: starColor(row.steff),
    radius,
    planetR: drawn * radius,
    drawn,
    enlarge: drawn / ratio,
    orbit,
    impact,
    impactKnown: row.impact != null,
    period: row.period,
    // Half-angle of the orbit during which the drawn body overlaps the stellar disc.
    halfWin: Math.asin(Math.min((Math.sqrt((1 + drawn) ** 2 - impact ** 2) * radius) / orbit, 0.95)),
    tilt: Math.asin(Math.min((impact * radius) / orbit, 0.9)) - HOME_ELEVATION,
    look,
    distance: orbit * 1.85 + 3.6,
  };
}

const IDLE = {
  kind: "none",
  color: starColor(5600),
  radius: 1.05,
  planetR: 0,
  drawn: 0.1,
  enlarge: 1,
  orbit: 3.4,
  impact: 0,
  period: 1,
  halfWin: 0.3,
  tilt: 0,
  look: PLANET_LOOKS[2],
  distance: 8.2,
  facing: 0.3,
};

function makeStarfield(screen) {
  const total = 7600;
  const pos = new Float32Array(total * 3);
  const col = new Float32Array(total * 3);
  const size = new Float32Array(total);
  const lum = new Float32Array(total);
  const tints = [starColor(3600), starColor(4800), starColor(5800), starColor(7500), starColor(11000)];
  const band = new THREE.Vector3(0.3, 1, 0.2).normalize();
  const v = new THREE.Vector3();
  for (let i = 0; i < total; i += 1) {
    v.set(Math.random() * 2 - 1, Math.random() * 2 - 1, Math.random() * 2 - 1).normalize();
    // A third of the stars crowd toward one great circle, a faint galactic plane.
    if (i % 3 === 0) v.addScaledVector(band, -v.dot(band) * 0.85).normalize();
    v.multiplyScalar(150 + Math.random() * 50);
    pos.set([v.x, v.y, v.z], i * 3);
    const tint = tints[Math.floor(Math.random() ** 1.6 * tints.length)];
    col.set([tint.r, tint.g, tint.b], i * 3);
    // Many faint stars, few bright ones: brightness follows a steep power law.
    const m = Math.random() ** 5;
    lum[i] = 0.16 + 0.84 * m;
    size[i] = 1.25 + 2.2 * m ** 1.4;
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geo.setAttribute("color", new THREE.BufferAttribute(col, 3));
  geo.setAttribute("size", new THREE.BufferAttribute(size, 1));
  geo.setAttribute("lum", new THREE.BufferAttribute(lum, 1));
  const mat = new THREE.ShaderMaterial({
    uniforms: { uTime: { value: 0 }, uPixel: { value: 1 }, uCenter: screen.uCenter, uR: screen.uR },
    vertexShader: `
      attribute float size; attribute float lum; attribute vec3 color;
      varying vec3 vColor; varying float vAlpha; uniform float uTime; uniform float uPixel;
      void main() {
        vColor = color;
        float seed = fract(sin(dot(position.xy, vec2(12.9898, 78.233))) * 43758.5453);
        float twinkle = seed > 0.9 ? 0.78 + 0.22 * sin(uTime * (0.5 + seed) + seed * 40.0) : 1.0;
        vAlpha = lum * twinkle;
        gl_PointSize = size * uPixel;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }`,
    fragmentShader: `
      uniform vec2 uCenter; uniform float uR;
      varying vec3 vColor; varying float vAlpha;
      void main() {
        float d = length(gl_PointCoord - 0.5);
        float core = smoothstep(0.5, 0.0, d);
        float a = core * core * vAlpha;
        // Leave quiet space around the star so it stays the one bright thing in frame.
        a *= mix(0.3, 1.0, smoothstep(1.4 * uR, 4.5 * uR, distance(gl_FragCoord.xy, uCenter)));
        gl_FragColor = vec4(vColor, a);
      }`,
    transparent: true,
    depthWrite: false,
  });
  return new THREE.Points(geo, mat);
}

/** Bake the faint galactic haze once into an equirectangular texture; drawing it per frame is then one texture fetch. */
function bakeHaze(renderer) {
  const rt = new THREE.WebGLRenderTarget(2048, 1024, {
    type: THREE.HalfFloatType,
    depthBuffer: false,
    generateMipmaps: false,
    minFilter: THREE.LinearFilter,
    magFilter: THREE.LinearFilter,
    wrapS: THREE.RepeatWrapping,
  });
  const quad = new THREE.Mesh(
    new THREE.PlaneGeometry(2, 2),
    new THREE.ShaderMaterial({
      vertexShader: `varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }`,
      fragmentShader: `${NOISE}
        varying vec2 vUv;
        void main() {
          float lon = (vUv.x - 0.5) * 6.2831853;
          float lat = (vUv.y - 0.5) * 3.14159265;
          vec3 d = vec3(cos(lat) * cos(lon), sin(lat), cos(lat) * sin(lon));
          vec3 band = normalize(vec3(0.3, 1.0, 0.2));
          float plane = dot(d, band);
          float glow = exp(-plane * plane * 34.0);
          float n = fbm(d * 5.0);
          float lanes = smoothstep(0.42, 0.7, fbm(d * 10.0 + 3.0));
          vec3 c = mix(vec3(0.04, 0.042, 0.05), vec3(0.1, 0.088, 0.076), n) * glow * (1.0 - 0.6 * lanes);
          gl_FragColor = vec4(c, 1.0);
        }`,
    })
  );
  quad.frustumCulled = false;
  const bake = new THREE.Scene();
  bake.add(quad);
  renderer.setRenderTarget(rt);
  renderer.render(bake, new THREE.Camera());
  renderer.setRenderTarget(null);
  quad.geometry.dispose();
  quad.material.dispose();
  return rt.texture;
}

function makeHaze(texture, screen) {
  return new THREE.Mesh(
    new THREE.SphereGeometry(230, 48, 32),
    new THREE.ShaderMaterial({
      side: THREE.BackSide,
      depthWrite: false,
      uniforms: { uMap: { value: texture }, uCenter: screen.uCenter, uR: screen.uR },
      vertexShader: `varying vec3 vDir; void main() { vDir = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
      fragmentShader: `
        uniform sampler2D uMap; uniform vec2 uCenter; uniform float uR; varying vec3 vDir;
        void main() {
          vec3 d = normalize(vDir);
          vec2 uv = vec2(atan(d.z, d.x) / 6.2831853 + 0.5, asin(clamp(d.y, -1.0, 1.0)) / 3.14159265 + 0.5);
          vec3 c = texture2D(uMap, uv).rgb;
          c *= mix(0.4, 1.0, smoothstep(1.4 * uR, 5.0 * uR, distance(gl_FragCoord.xy, uCenter)));
          c += (fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) - 0.5) / 255.0;
          gl_FragColor = vec4(c, 1.0);
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }`,
    })
  );
}

function makeStar() {
  const uniforms = {
    uTime: { value: 0 },
    uColor: { value: new THREE.Color() },
    uFade: { value: 1 },
    uBright: { value: 1 },
  };
  const mesh = new THREE.Mesh(
    new THREE.SphereGeometry(1, 96, 64),
    new THREE.ShaderMaterial({
      uniforms,
      vertexShader: `
        varying vec3 vPos; varying vec3 vNormal; varying vec3 vView;
        void main() {
          vPos = position;
          vNormal = normalize(normalMatrix * normal);
          vec4 mv = modelViewMatrix * vec4(position, 1.0);
          vView = normalize(-mv.xyz);
          gl_Position = projectionMatrix * mv;
        }`,
      fragmentShader: `${NOISE}
        uniform float uTime; uniform vec3 uColor; uniform float uFade; uniform float uBright;
        varying vec3 vPos; varying vec3 vNormal; varying vec3 vView;

        vec3 hash3(vec3 p) {
          p = vec3(dot(p, vec3(127.1, 311.7, 74.7)), dot(p, vec3(269.5, 183.3, 246.1)), dot(p, vec3(113.5, 271.9, 124.6)));
          return fract(sin(p) * 43758.5453);
        }
        // Convection cells: x = distance to the nearest cell centre, y = distance to the second nearest, z = id of the nearest.
        vec3 cells(vec3 p, float t) {
          vec3 i = floor(p); vec3 f = fract(p);
          float d1 = 8.0; float d2 = 8.0; float id = 0.0;
          for (int z = -1; z <= 1; z++) for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
            vec3 g = vec3(float(x), float(y), float(z));
            vec3 o = hash3(i + g);
            vec3 r = g + 0.5 + 0.38 * sin(t * 0.22 + 6.2831 * o) - f;
            float d = dot(r, r);
            if (d < d1) { d2 = d1; d1 = d; id = o.x; } else if (d < d2) { d2 = d; }
          }
          return vec3(sqrt(d1), sqrt(d2), id);
        }

        void main() {
          float mu = clamp(dot(vNormal, vView), 0.0, 1.0);
          // Granules: bright cell interiors, dark intergranular lanes; a coarser layer gives the mesh of larger flows.
          vec3 fine = cells(vPos * 12.0, uTime);
          vec3 coarse = cells(vPos * 3.5 + 5.0, uTime * 0.5);
          float lane = smoothstep(0.0, 0.55, fine.y - fine.x);
          float flow = smoothstep(0.0, 0.5, coarse.y - coarse.x);
          float bright = mix(0.74, 1.0, lane) * mix(0.9, 1.0, flow);
          // Temperature: hotter cells run whiter, cooler ones redder, with slow large-scale patchiness.
          float temp = clamp(0.5 + (fine.z - 0.5) * 0.4 + (fbm(vPos * 3.2 + 2.0) - 0.5) * 0.9, 0.0, 1.0);
          vec3 hot = mix(uColor, vec3(1.0, 0.94, 0.82), 0.2);
          vec3 cool = uColor * vec3(1.0, 0.66, 0.42);
          vec3 c = mix(cool, hot, temp) * bright;
          c = mix(vec3(dot(c, vec3(0.3, 0.59, 0.11))), c, 1.5); // ACES desaturates bright discs; put some colour back
          // A few restrained spots at mid latitudes.
          float lat = smoothstep(0.78, 0.3, abs(vPos.y));
          float spot = smoothstep(0.68, 0.76, fbm(vPos * 1.7 + 7.0)) * lat;
          c *= 1.0 - 0.42 * spot;
          // Limb darkening: the edge shows cooler, higher layers.
          float limb = 1.0 - 0.58 * (1.0 - mu) - 0.1 * (1.0 - mu) * (1.0 - mu);
          c *= mix(vec3(1.0, 0.72, 0.5), vec3(1.0), pow(mu, 0.35));
          gl_FragColor = vec4(c * limb * 0.72 * uFade * uBright, 1.0);
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }`,
    })
  );
  return { mesh, uniforms };
}

/** Billboard halo; `scale` is its diameter in star radii, brightness falls off from the stellar limb outward. */
function makeGlow(scale, strength, falloff, streamers) {
  const uniforms = {
    uColor: { value: new THREE.Color() },
    uFade: { value: 1 },
    uBright: { value: 1 },
    uStrength: { value: strength },
    uEdge: { value: 2 / scale },
    uFalloff: { value: falloff },
    uStreamers: { value: streamers },
    uTime: { value: 0 },
  };
  const sprite = new THREE.Mesh(
    new THREE.PlaneGeometry(1, 1),
    new THREE.ShaderMaterial({
      uniforms,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      vertexShader: `
        varying vec2 vUv;
        void main() {
          vUv = uv - 0.5;
          vec4 mv = modelViewMatrix * vec4(0.0, 0.0, 0.0, 1.0);
          mv.xy += position.xy * vec2(length(modelMatrix[0].xyz));
          gl_Position = projectionMatrix * mv;
        }`,
      fragmentShader: `${NOISE}
        uniform vec3 uColor; uniform float uFade; uniform float uBright; uniform float uStrength;
        uniform float uEdge; uniform float uFalloff; uniform float uStreamers; uniform float uTime; varying vec2 vUv;
        void main() {
          float d = length(vUv) * 2.0;
          float t = clamp((d - uEdge * 0.96) / (1.0 - uEdge), 0.0, 1.0);
          float g = pow(1.0 - t, uFalloff) * smoothstep(1.0, 0.85, d) * smoothstep(uEdge * 0.75, uEdge, d) * uStrength;
          // Faint radial structure in the outer corona, never flames.
          float ang = atan(vUv.y, vUv.x);
          float st = 0.72 + 0.28 * noise(vec3(cos(ang) * 2.4, sin(ang) * 2.4, uTime * 0.03));
          g *= mix(1.0, st, uStreamers);
          gl_FragColor = vec4(uColor * g * uFade * uBright, 1.0);
        }`,
    })
  );
  sprite.userData.baseScale = scale;
  return { sprite, uniforms };
}

function makePlanet() {
  const uniforms = {
    uBase: { value: new THREE.Color() },
    uBand: { value: new THREE.Color() },
    uAtmo: { value: new THREE.Color() },
    uAtmoOn: { value: 1 },
    uFade: { value: 1 },
    uSeed: { value: 0 },
  };
  const mesh = new THREE.Mesh(
    new THREE.SphereGeometry(1, 64, 48),
    new THREE.ShaderMaterial({
      uniforms,
      transparent: true,
      vertexShader: `
        varying vec3 vWorld; varying vec3 vNormalW; varying vec3 vPos;
        void main() {
          vPos = position;
          vec4 w = modelMatrix * vec4(position, 1.0);
          vWorld = w.xyz;
          vNormalW = normalize(mat3(modelMatrix) * normal);
          gl_Position = projectionMatrix * viewMatrix * w;
        }`,
      fragmentShader: `${NOISE}
        uniform vec3 uBase; uniform vec3 uBand; uniform vec3 uAtmo; uniform float uAtmoOn; uniform float uFade; uniform float uSeed;
        varying vec3 vWorld; varying vec3 vNormalW; varying vec3 vPos;
        void main() {
          vec3 N = normalize(vNormalW);
          vec3 L = normalize(-vWorld);
          vec3 V = normalize(cameraPosition - vWorld);
          float ndl = dot(N, L);
          float day = smoothstep(-0.1, 0.4, ndl);
          float bands = fbm(vec3(vPos.y * 7.0 + fbm(vPos * 3.0 + uSeed) * 1.6, uSeed, 0.0));
          float fine = fbm(vPos * 9.0 + uSeed);
          vec3 albedo = mix(uBase, uBand, bands) * (0.88 + 0.24 * fine);
          vec3 c = albedo * (0.012 + 1.3 * day * max(ndl, 0.0) + 0.05 * day);
          float rim = pow(1.0 - max(dot(N, V), 0.0), 3.0);
          float lit = smoothstep(-0.35, 0.25, ndl);
          c += uAtmo * rim * lit * 0.9 * uAtmoOn;
          // Seen against the star, the unlit side is a silhouette edged by light scattered through its atmosphere.
          float against = smoothstep(0.1, -0.9, dot(V, L));
          c += uAtmo * pow(rim, 3.5) * against * 1.5 * uAtmoOn;
          gl_FragColor = vec4(c, uFade);
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }`,
    })
  );
  return { mesh, uniforms };
}

/** Orbit ring that hides itself where it would draw across the stellar disc, so the transit stays clean. */
function makeOrbit() {
  const pts = [];
  for (let i = 0; i <= 256; i += 1) {
    const a = (i / 256) * Math.PI * 2;
    pts.push(new THREE.Vector3(Math.sin(a), 0, Math.cos(a)));
  }
  const uniforms = { uColor: { value: new THREE.Color(0x8aafc0) }, uOpacity: { value: 0.24 }, uR: { value: 1 } };
  const line = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints(pts),
    new THREE.ShaderMaterial({
      uniforms,
      transparent: true,
      depthWrite: false,
      vertexShader: `
        uniform float uR; varying float vMask;
        void main() {
          vec4 mv = viewMatrix * modelMatrix * vec4(position, 1.0);
          vec4 sc = viewMatrix * vec4(0.0, 0.0, 0.0, 1.0);
          float off = length(mv.xy / -mv.z - sc.xy / -sc.z);
          float rad = uR / -sc.z;
          float front = step(sc.z, mv.z);
          vMask = 1.0 - front * (1.0 - smoothstep(rad * 0.97, rad * 1.12, off));
          gl_Position = projectionMatrix * mv;
        }`,
      fragmentShader: `uniform vec3 uColor; uniform float uOpacity; varying float vMask; void main() { gl_FragColor = vec4(uColor, uOpacity * vMask); }`,
    })
  );
  return { line, uniforms };
}

export function createScene(canvas, { onHover, onFrame, onMode } = {}) {
  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
  } catch {
    return { failed: true, setSystem() {}, setActive() {}, setFocus() {}, setPlaying() {}, replay() {}, scrub() {}, setView() {} };
  }
  let pixelRatio = Math.min(window.devicePixelRatio || 1, 1.75);
  renderer.setPixelRatio(pixelRatio);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.0;
  renderer.setClearColor(0x08090b, 1);

  const reduce = prefersReducedMotion();
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(36, 1, 0.1, 600);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.06;
  controls.enablePan = false;
  controls.minDistance = 2.5;
  controls.maxDistance = 26;
  controls.rotateSpeed = 0.5;
  controls.zoomSpeed = 0.55;
  controls.autoRotate = true;
  controls.autoRotateSpeed = 0.18;

  // Star position and size in drawing-buffer pixels, shared by the background shaders.
  const screen = { uCenter: { value: new THREE.Vector2() }, uR: { value: 100 } };
  const field = makeStarfield(screen);
  field.material.uniforms.uPixel.value = pixelRatio;
  const sky = new THREE.Group();
  sky.add(makeHaze(bakeHaze(renderer), screen), field);
  scene.add(sky);

  const system = new THREE.Group();
  const star = makeStar();
  const glowNear = makeGlow(3.2, 0.7, 5, 0);
  const glowFar = makeGlow(14, 0.3, 7, 1);
  const planet = makePlanet();
  const orbitPlane = new THREE.Group();
  const ring = makeOrbit();
  orbitPlane.add(ring.line, planet.mesh);
  system.add(glowFar.sprite, glowNear.sprite, star.mesh, orbitPlane);
  scene.add(system);

  const brightUniforms = [star.uniforms, glowNear.uniforms, glowFar.uniforms];
  let cur = IDLE;
  let flight = null;
  let viewMode = "observer";
  let angle = 0;
  let playing = !reduce;
  let forceEmit = true;
  let active = true;
  let last = performance.now();
  const obs = { n: new THREE.Vector3(), right: new THREE.Vector3(), up: new THREE.Vector3() };
  const tmp = new THREE.Vector3();
  const tmp2 = new THREE.Vector3();

  function setMode(mode) {
    if (viewMode === mode) return;
    viewMode = mode;
    onMode?.(mode);
  }

  function apply(sys) {
    cur = sys;
    star.mesh.scale.setScalar(sys.radius);
    for (const u of [star.uniforms, glowNear.uniforms, glowFar.uniforms]) u.uColor.value.copy(sys.color);
    glowNear.sprite.scale.setScalar(glowNear.sprite.userData.baseScale * sys.radius);
    glowFar.sprite.scale.setScalar(glowFar.sprite.userData.baseScale * sys.radius);
    ring.line.scale.setScalar(sys.orbit);
    ring.uniforms.uR.value = sys.radius;
    ring.line.visible = sys.kind !== "none";
    // Face the orbit's near side to the observer so the transit crosses the disc at the fitted impact.
    orbitPlane.rotation.set(sys.tilt, sys.facing, 0, "YXZ");
    planet.mesh.visible = sys.kind !== "none";
    planet.mesh.scale.setScalar(sys.planetR || 0.1);
    const occulter = sys.kind === "occulter";
    planet.uniforms.uBase.value.set(occulter ? "#34363b" : sys.look.base);
    planet.uniforms.uBand.value.set(occulter ? "#4a4c52" : sys.look.band);
    planet.uniforms.uAtmo.value.set(sys.look.atmo);
    planet.uniforms.uAtmoOn.value = occulter ? 0 : 1;
    planet.uniforms.uSeed.value = Math.random() * 10;
    controls.minDistance = sys.radius * 2.4;
    // The observer is the direction the camera starts from; the light curve is measured along it whatever the camera does.
    obs.n.setFromSphericalCoords(1, Math.PI / 2 - HOME_ELEVATION, sys.facing);
    obs.right.set(0, 1, 0).cross(obs.n).normalize();
    obs.up.crossVectors(obs.n, obs.right);
    angle = reduce || sys.kind === "none" ? 0 : -sys.halfWin * 1.6;
    playing = !reduce && sys.kind !== "none";
    forceEmit = true;
  }
  apply(IDLE);
  camera.position.setFromSphericalCoords(IDLE.distance, Math.PI / 2 - HOME_ELEVATION, IDLE.facing);

  function setFade(f) {
    star.uniforms.uFade.value = f;
    glowNear.uniforms.uFade.value = f;
    glowFar.uniforms.uFade.value = f;
    planet.uniforms.uFade.value = f;
    ring.uniforms.uOpacity.value = 0.24 * f;
  }

  function startFlight({ to, dur, bump = 0, swap = null, sky: skyTurn = 0 }) {
    if (flight?.swap && !flight.swapped) flight.swap(); // never leave the scene on a half-finished handover
    const from = new THREE.Spherical().setFromVector3(camera.position);
    to.theta = from.theta + wrap(to.theta - from.theta);
    controls.enabled = false;
    flight = { start: performance.now(), dur: reduce ? 320 : dur, from, to, bump, swap, swapped: false, skyTurn, skyFrom: sky.rotation.y };
  }

  /** Fly to a new system: the old one fades, the camera drifts toward the new star, the new one fades in. */
  function setSystem(row) {
    const from = new THREE.Spherical().setFromVector3(camera.position);
    const theta = from.theta + (row ? 0.7 : 0.25);
    const next = { ...(row ? systemFor(row) : IDLE), facing: theta };
    controls.autoRotate = !row;
    setMode("observer");
    startFlight({
      to: new THREE.Spherical(next.distance, Math.PI / 2 - HOME_ELEVATION, theta),
      dur: 1500,
      bump: 2.6,
      sky: 0.22,
      swap: () => apply(next),
    });
    return next;
  }

  function setView(mode) {
    const orbitView = mode === "orbit";
    setMode(mode);
    controls.autoRotate = false;
    startFlight({
      to: new THREE.Spherical(cur.distance * (orbitView ? 1.1 : 1), Math.PI / 2 - (orbitView ? ORBIT_ELEVATION : HOME_ELEVATION), cur.facing),
      dur: 1000,
    });
  }
  controls.addEventListener("start", () => setMode("free"));

  function stepFlight(now) {
    const f = flight;
    const t = clamp((now - f.start) / f.dur, 0, 1);
    if (f.swap) {
      if (reduce) setFade(t < 0.5 ? 1 - t * 2 : (t - 0.5) * 2);
      else if (t < 0.4) {
        const k = easeInOut(t / 0.4);
        setFade(1 - k);
        system.scale.setScalar(1 - 0.12 * k);
      } else {
        const k = easeOut((t - 0.4) / 0.6);
        setFade(k);
        system.scale.setScalar(0.88 + 0.12 * k);
      }
      if (!f.swapped && t >= (reduce ? 0.5 : 0.4)) {
        f.swap();
        f.swapped = true;
      }
    }
    if (!reduce) {
      const k = easeInOut(t);
      camera.position.setFromSphericalCoords(
        f.from.radius + (f.to.radius - f.from.radius) * k + Math.sin(Math.PI * t) * f.bump,
        f.from.phi + (f.to.phi - f.from.phi) * k,
        f.from.theta + (f.to.theta - f.from.theta) * k
      );
      sky.rotation.y = f.skyFrom + f.skyTurn * k;
    } else if (t >= 1) {
      camera.position.setFromSphericalCoords(f.to.radius, f.to.phi, f.to.theta);
    }
    camera.lookAt(0, 0, 0);
    if (t >= 1) {
      flight = null;
      if (f.swap) {
        setFade(1);
        system.scale.setScalar(1);
      }
      controls.enabled = true;
      controls.update();
    }
  }

  const ray = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  let pointerMoved = false;
  let pointerClient = null;
  canvas.addEventListener("pointermove", (e) => {
    const rect = canvas.getBoundingClientRect();
    pointer.set(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
    pointerClient = { x: e.clientX, y: e.clientY };
    pointerMoved = true;
  });
  canvas.addEventListener("pointerleave", () => {
    pointerClient = null;
    onHover?.(null);
  });

  function hoverCheck() {
    if (!pointerMoved || !onHover) return;
    pointerMoved = false;
    if (!pointerClient || flight) return onHover(null);
    ray.setFromCamera(pointer, camera);
    const targets = planet.mesh.visible ? [planet.mesh, star.mesh] : [star.mesh];
    const hit = ray.intersectObjects(targets, false)[0];
    onHover(hit ? { object: hit.object === star.mesh ? "star" : "body", ...pointerClient } : null);
  }

  let focus = null;

  /** Centre the system in the part of the canvas the panels leave open, and shrink it to fit that area. */
  function resize() {
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    if (focus) {
      camera.setViewOffset(w, h, w / 2 - (focus.x + focus.width / 2), h / 2 - (focus.y + focus.height / 2), w, h);
      camera.zoom = Math.min(1, Math.max(0.45, (Math.min(focus.height, focus.width * 0.8) / h) * 1.35));
    } else {
      camera.clearViewOffset();
      camera.zoom = 1;
    }
    camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(canvas);
  resize();

  function updateScreen() {
    camera.updateMatrixWorld();
    const w = renderer.domElement.width;
    const h = renderer.domElement.height;
    tmp.set(0, 0, 0).project(camera);
    screen.uCenter.value.set((tmp.x * 0.5 + 0.5) * w, (tmp.y * 0.5 + 0.5) * h);
    tmp2.setFromMatrixColumn(camera.matrixWorld, 0).multiplyScalar(cur.radius).project(camera);
    screen.uR.value = Math.max(Math.abs((tmp2.x - tmp.x) * 0.5 * w), 1);
  }

  /** Playback speed in rad/s: slow across the transit so the crossing can be watched, quicker around the far side. */
  function omega(a) {
    return 0.16 + 0.74 * smooth(cur.halfWin * 1.2, cur.halfWin * 3.2, Math.abs(a));
  }

  const slider = () => cur.halfWin * 1.8; // scrubber spans a little more than first to last contact

  /** Place the body and measure the transit from the observer's line of sight. */
  function advance(dt) {
    if (cur.kind === "none") {
      for (const u of brightUniforms) u.uBright.value = 1;
      if (forceEmit) {
        forceEmit = false;
        onFrame?.(null);
      }
      return;
    }
    const before = angle;
    if (playing) angle = wrap(angle + omega(angle) * dt);
    planet.mesh.position.set(Math.sin(angle) * cur.orbit, 0, Math.cos(angle) * cur.orbit);
    planet.mesh.rotation.y += dt * 0.15;

    tmp.copy(planet.mesh.position).applyEuler(orbitPlane.rotation);
    const u = tmp.dot(obs.right);
    const v = tmp.dot(obs.up);
    const overlap = tmp.dot(obs.n) > 0 ? overlapArea(cur.radius, cur.planetR, Math.hypot(u, v)) : 0;
    const frac = overlap / (Math.PI * cur.planetR ** 2);
    const flux = 1 - DEMO_DIP * frac;
    for (const b of brightUniforms) b.uBright.value = flux;

    if (angle !== before || forceEmit) {
      forceEmit = false;
      const contact = 2 * cur.radius * Math.sqrt(Math.max((1 + cur.drawn) ** 2 - cur.impact ** 2, 1e-3));
      onFrame?.({
        s: clamp(0.5 + wrap(angle) / (2 * slider()), 0, 1),
        xDur: u / contact, // position in transit durations, so the contacts sit at -0.5 and +0.5
        xDays: (wrap(angle) / (2 * Math.PI)) * cur.period,
        frac,
        flux,
        playing,
      });
    }
  }

  let frameMs = 16;
  function frame(now) {
    requestAnimationFrame(frame);
    if (!active) return;
    const dt = Math.min((now - last) / 1000, 0.05);
    last = now;
    // Ordinary laptops: shed resolution before dropping frames.
    frameMs += (dt * 1000 - frameMs) * 0.03;
    if (frameMs > 26 && pixelRatio > 1) {
      pixelRatio = Math.max(1, pixelRatio - 0.25);
      renderer.setPixelRatio(pixelRatio);
      field.material.uniforms.uPixel.value = pixelRatio;
      resize();
      frameMs = 16;
    }
    const time = now / 1000;
    star.uniforms.uTime.value = time;
    glowFar.uniforms.uTime.value = time;
    field.material.uniforms.uTime.value = time;
    star.mesh.rotation.y += dt * 0.02;
    advance(dt);
    if (flight) stepFlight(now);
    else controls.update();
    updateScreen();
    hoverCheck();
    renderer.render(scene, camera);
  }
  requestAnimationFrame(frame);

  return {
    failed: false,
    setSystem,
    setView,
    setFocus(rect) {
      focus = rect;
      resize();
    },
    setActive(value) {
      active = value;
      last = performance.now();
    },
    setPlaying(value) {
      playing = value && cur.kind !== "none";
      forceEmit = true;
    },
    replay() {
      if (cur.kind === "none") return;
      angle = -cur.halfWin * 1.6;
      playing = true;
      forceEmit = true;
    },
    /** Jump to a position on the scrubber (0..1, centre = mid-transit) and hold there. */
    scrub(s) {
      if (cur.kind === "none") return;
      angle = (s - 0.5) * 2 * slider();
      playing = false;
      forceEmit = true;
    },
  };
}
