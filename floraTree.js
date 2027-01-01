/**
 * Loads a plant from Free Tree into a THREE.Group wrapping a THREE.LOD whose foliage and shadows sway in the wind.
 *
 *   const tree = await loadFloraTree(new GLTFLoader());
 *   scene.add(tree);
 *   tree.setWind(1.2, Math.PI / 4);
 *   renderer.setAnimationLoop((milliseconds) => tree.update(milliseconds / 1000));
 *   // Call tree.dispose() after removing it from the scene to release GPU resources.
 *
 * Do not clone the returned group: Three.js Object3D.clone() drops custom shadow materials, loses setWind/update/dispose,
 * and shares wind uniforms. Call loadFloraTree once per distinct plant, or construct an InstancedMesh copying the visible
 * material, customDepthMaterial, customDistanceMaterial and onBeforeShadow callback. If you scale a moving plant below 1.0,
 * disable frustumCulled on moving meshes or expand their bounds proportionally to 1 / minScale because wind is in world metres.
 */
import * as THREE from "three";

/** The plant's identity, height in metres, scale flag, LOD distances and per-level baked materials. */
const PLANT_NAME = "gum_scribbly_s1";
const HEIGHT = 10.744;
const IRL_SCALE = false;
const DISTANCES = [0, 17.2, 37.6, 75.2, 150.4];
const COLLIDERS = "colliders.json";
const BAKED_LEVELS = [[],[],[],[],[]];
/** How much nearer than its distance the camera has to come before a level gives way to the finer one. */
const HYSTERESIS = 0.05;

const WIND_GLSL = /* glsl */ `
uniform float uFloraTime;
uniform float uFloraWind;
uniform float uFloraHeight;
uniform vec3 uFloraHeading;
// TEXCOORD_2 is trunk bend and branch sway. TEXCOORD_3 is leaf flutter and occlusion.
#ifndef USE_UV2
attribute vec2 uv2;
#endif
#ifndef USE_UV3
attribute vec2 uv3;
#endif

// World-space vertex displacement in metres.
vec3 floraWindOffset(vec3 position, vec3 normal, vec3 root) {
  if (uFloraWind <= 0.0) return vec3(0.0);
  float miniature = clamp(uFloraHeight / 3.0, 0.14, 1.0);
  float gust = 0.65 + 0.35 * sin(uFloraTime * 0.55 + dot(root.xz, vec2(0.13, 0.17)));
  float phase = dot(root.xz, vec2(1.7, 2.3));
  float bend = uv2.x * uFloraHeight * 0.022 * (gust + 0.35 * sin(uFloraTime * 1.1 + phase));
  float wave = sin(uFloraTime * 1.9 + phase + dot(position, vec3(0.55, 0.35, 0.60)));
  vec3 sway = (uFloraHeading * wave + vec3(0.0, 0.55 * cos(uFloraTime * 1.5 + phase + position.x), 0.0))
    * uv2.y * 0.065 * gust;
  float shiver = sin(uFloraTime * 7.3 + dot(position, vec3(2.1, 2.9, 2.5)));
  vec3 flutter = normal * shiver * uv3.x * 0.010 * gust;
  return (uFloraHeading * bend + (sway + flutter) * miniature) * uFloraWind;
}
`;
const DISPLACE_GLSL = /* glsl */ `
#include <begin_vertex>
if (uFloraWind > 0.0) {
  mat4 floraPlace = modelMatrix;
  #ifdef USE_INSTANCING
    floraPlace = modelMatrix * instanceMatrix;
  #endif
  mat3 floraTurn = mat3(floraPlace);
  if (abs(determinant(floraTurn)) > 1e-8) {
    mat3 floraInv = inverse(floraTurn);
    vec3 floraNormal = transpose(floraInv) * normal;
    float floraLen = length(floraNormal);
    vec3 floraWorldNormal = floraLen > 1e-6 ? floraNormal / floraLen : vec3(0.0, 1.0, 0.0);
    vec3 floraMoved = floraWindOffset(position, floraWorldNormal, floraPlace[3].xyz);
    transformed += floraInv * floraMoved;
  }
}
`;
const SHADER_REVISION = "flora-r2";

/** Capture any caller-defined key function or compile hook before Flora wraps `onBeforeCompile`. */
function captureCallerKey(material) {
  material.userData = material.userData ?? {};
  if (material.userData.floraCallerKeyCaptured) return;
  material.userData.floraCallerKeyCaptured = true;
  const hasCustomKey = material.customProgramCacheKey !== THREE.Material.prototype.customProgramCacheKey;
  const hasCustomCompile = material.onBeforeCompile !== THREE.Material.prototype.onBeforeCompile;
  material.userData.floraCallerKeyFn = hasCustomKey ? material.customProgramCacheKey : null;
  material.userData.floraCallerCompileKey = !hasCustomKey && hasCustomCompile ? material.onBeforeCompile.toString() : "";
}

/** Chain a custom program cache key onto `material` while keeping dynamic caller keys live. */
function appendCacheKey(material, tag) {
  captureCallerKey(material);
  const tags = (material.userData.floraCacheTags ??= []);
  if (!tags.includes(tag)) tags.push(tag);
  material.customProgramCacheKey = function () {
    const fn = material.userData.floraCallerKeyFn;
    const base = typeof fn === "function" ? fn.call(this) : material.userData.floraCallerCompileKey;
    return base ? `${base}|${tags.join("|")}` : tags.join("|");
  };
}

/** Chain an `onBeforeCompile` callback onto `material` without overwriting prior hooks. */
function chainCompile(material, patch) {
  captureCallerKey(material);
  const prev = material.onBeforeCompile;
  material.onBeforeCompile = function (shader, renderer) {
    if (typeof prev === "function") prev.call(this, shader, renderer);
    patch(shader, renderer);
  };
}

/** Replace `anchor` in `source` with `replacement`, throwing if Three.js removed the hook point. */
function patchChunk(source, anchor, replacement) {
  if (!source.includes(anchor)) {
    throw new Error(`Flora Three.js kit expected shader chunk ${anchor}`);
  }
  return source.replace(anchor, replacement);
}

/** Expand bounding volumes conservatively for max wind strength (3x) so swaying crowns stay inside the frustum. */
function expandWindBounds(geometry, height) {
  if (!geometry || geometry.userData.floraBoundsExpanded) return;
  const margin = Math.max(0.10 * height + 0.30, 0.35);
  if (!geometry.boundingBox) geometry.computeBoundingBox();
  if (geometry.boundingBox) geometry.boundingBox.expandByScalar(margin);
  if (!geometry.boundingSphere) geometry.computeBoundingSphere();
  if (geometry.boundingSphere) geometry.boundingSphere.radius += margin;
  geometry.userData.floraBoundsExpanded = true;
}

/** Apply Flora wind vertex displacement once per `material`. */
function addWind(material, uniforms) {
  if (material.userData?.floraWindPrepared) return material;
  material.userData = { ...material.userData, floraWindPrepared: true };
  chainCompile(material, (shader) => {
    Object.assign(shader.uniforms, uniforms);
    shader.vertexShader = WIND_GLSL + patchChunk(shader.vertexShader, "#include <begin_vertex>", DISPLACE_GLSL);
  });
  appendCacheKey(material, `${SHADER_REVISION}-wind`);
  return material;
}

const WOOD = "trunk_static";
const WEBS = "web_mask";
const ICE = "ice_mask";
const STILL = [WOOD, "corruption_static", "petrified_static", "bark_decay_static", "vessel_static", "char_static", "nurse_static", "inner_core_static"];
const FINE = ["overgrowth_mask", "corruption_mask", "lightning_mask", "fungal_mask"];
const STATIC_FINE = ["lightning_mask", "fungal_mask"];
const NO_TRANSMIT = [WOOD, "vessel_static", "corruption_static", "petrified_static", "bark_decay_static", "char_static", "nurse_static", "lightning_mask", "fungal_mask"];
const BAKED_MARK = "_baked_";
const VINE_THICKNESS = 0.78;
const ICE_CUTOFF = 0.35;

const SILK_GLSL = /* glsl */ `
#include <map_fragment>
if (diffuseColor.a < 0.3) discard;
float noise = fract(52.9829189 * fract(dot(floor(gl_FragCoord.xy), vec2(0.06711056, 0.00583715))));
if (noise > 0.42) discard;
`;
const ICE_SHADOW_GLSL = /* glsl */ `
#include <alphatest_fragment>
float floraIceNoise = fract(52.9829189 * fract(dot(floor(gl_FragCoord.xy), vec2(0.06711056, 0.00583715))));
if (floraIceNoise > 0.38) discard;
`;
const KEEP_FRONT_NORMAL_GLSL = /* glsl */ `
#include <normal_fragment_begin>
#ifdef DOUBLE_SIDED
  normal *= faceDirection;
  nonPerturbedNormal = normal;
  #if defined( USE_NORMALMAP_TANGENTSPACE ) || defined( USE_CLEARCOAT_NORMALMAP ) || defined( USE_ANISOTROPY )
    #ifdef USE_TANGENT
      tbn[ 0 ] *= faceDirection;
      tbn[ 1 ] *= faceDirection;
    #endif
    tbn[ 2 ] = normal;
  #endif
#endif
`;
const TRANSMIT_PARS_GLSL = /* glsl */ `
#include <lights_physical_pars_fragment>
uniform float uFloraTranslucency;
uniform float uFloraThicknessFallback;
uniform vec3 uFloraTransmitTint;
float floraThickness = 0.5;
void RE_Direct_Flora(
  const in IncidentLight directLight,
  const in vec3 geometryPosition,
  const in vec3 geometryNormal,
  const in vec3 geometryViewDir,
  const in vec3 geometryClearcoatNormal,
  const in PhysicalMaterial material,
  inout ReflectedLight reflectedLight
) {
  RE_Direct_Physical(directLight, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight);
  float floraBack = max(dot(-geometryNormal, directLight.direction), 0.0);
  float floraWrap = max(dot(-geometryViewDir, directLight.direction), 0.0);
  float floraClear = clamp(1.0 - floraThickness, 0.0, 1.0);
  float floraScatter = (0.55 * floraBack + 0.35 * pow(floraWrap, 3.0)) * floraClear * uFloraTranslucency;
  vec3 floraAlbedo = max(material.diffuseColor, vec3(0.0));
  vec3 floraGlow = floraAlbedo * pow(max(floraAlbedo, vec3(1e-4)), vec3(-0.2)) * uFloraTransmitTint;
  reflectedLight.directDiffuse += directLight.color * RECIPROCAL_PI * floraGlow * floraScatter;
}
#undef RE_Direct
#define RE_Direct RE_Direct_Flora
`;
const TRANSMIT_THICKNESS_GLSL = /* glsl */ `
#include <roughnessmap_fragment>
#ifdef USE_ROUGHNESSMAP
  floraThickness = texelRoughness.b;
#else
  floraThickness = uFloraThicknessFallback;
#endif
`;
const BARK_WEATHER_VERT_PARS = /* glsl */ `
#ifndef USE_UV2
attribute vec2 uv2;
#endif
#ifndef USE_UV3
attribute vec2 uv3;
#endif
varying vec3 vFloraPlace;
varying vec3 vFloraWorldNormal;
varying vec4 vFloraWeather;
`;
const BARK_WEATHER_VERT_BODY = /* glsl */ `
#include <begin_vertex>
mat4 floraBarkPlace = modelMatrix;
#ifdef USE_INSTANCING
  floraBarkPlace = modelMatrix * instanceMatrix;
#endif
mat3 floraBarkTurn = mat3(floraBarkPlace);
vFloraPlace = position;
vFloraWorldNormal = abs(determinant(floraBarkTurn)) > 1e-8
  ? transpose(inverse(floraBarkTurn)) * normal
  : vec3(0.0, 1.0, 0.0);
vFloraWeather = vec4(uv2, uv3);
`;
const BARK_WEATHER_FRAG_PARS = /* glsl */ `
#include <common>
uniform float uFloraBarkHeight;
uniform float uFloraBarkMoss;
uniform float uFloraBarkDamp;
uniform float uFloraBarkFoot;
varying vec3 vFloraPlace;
varying vec3 vFloraWorldNormal;
varying vec4 vFloraWeather;
float floraWeatherAo = 1.0;

float floraHash13(vec3 p) {
  p = fract(p * 0.1031);
  p += dot(p, p.zyx + 31.32);
  return fract((p.x + p.y) * p.z);
}

float floraNoise3(vec3 p) {
  vec3 i = floor(p);
  vec3 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(mix(floraHash13(i), floraHash13(i + vec3(1.0, 0.0, 0.0)), f.x),
      mix(floraHash13(i + vec3(0.0, 1.0, 0.0)), floraHash13(i + vec3(1.0, 1.0, 0.0)), f.x), f.y),
    mix(mix(floraHash13(i + vec3(0.0, 0.0, 1.0)), floraHash13(i + vec3(1.0, 0.0, 1.0)), f.x),
      mix(floraHash13(i + vec3(0.0, 1.0, 1.0)), floraHash13(i + vec3(1.0, 1.0, 1.0)), f.x), f.y),
    f.z
  );
}

float floraBandNoise(vec3 p, float frequency, float pixel) {
  return mix(0.5, floraNoise3(p * frequency), 1.0 - smoothstep(0.22, 0.58, pixel * frequency));
}
`;
const BARK_WEATHER_FRAG_BODY = /* glsl */ `
#include <roughnessmap_fragment>
{
  float floraPixel = length(fwidth(vFloraPlace));
  #ifdef USE_ROUGHNESSMAP
    float floraRelief = smoothstep(0.35, 0.95, texelRoughness.r);
  #else
    float floraRelief = 0.5;
  #endif
  float floraUp = length(vFloraWorldNormal) > 1e-6 ? normalize(vFloraWorldNormal).y : 0.0;
  float floraLedge = smoothstep(0.30, 0.92, floraUp);
  float floraHold = (vFloraWeather.x * 1.35 + floraLedge * vFloraWeather.z * 0.85) * uFloraBarkMoss;
  float floraPatches = floraBandNoise(vFloraPlace, 3.3, floraPixel) * 0.65 + floraBandNoise(vFloraPlace, 13.0, floraPixel) * 0.35;
  float floraMoss = smoothstep(0.50, 0.78, floraHold + 0.55 * (floraPatches - 0.5) + 0.35 * (0.5 - floraRelief)) * step(0.05, floraHold);
  float floraTuft = floraBandNoise(vFloraPlace, 95.0, floraPixel) * 0.6 + floraBandNoise(vFloraPlace, 41.0, floraPixel) * 0.4;
  vec3 floraVelvet = mix(vec3(0.030, 0.050, 0.010), vec3(0.130, 0.170, 0.030), clamp(floraTuft * floraTuft * 1.3, 0.0, 1.0));
  diffuseColor.rgb = mix(diffuseColor.rgb, floraVelvet, floraMoss * 0.88);
  float floraRagged = 0.30 * (floraBandNoise(vFloraPlace, 5.0, floraPixel) - 0.5);
  float floraWet = clamp(smoothstep(0.08, 0.80, vFloraWeather.y + floraRagged) * mix(0.55, 1.0, vFloraWeather.z) * uFloraBarkDamp, 0.0, 1.0);
  float floraFoot = mix(1.0, smoothstep(-0.02, 0.45, vFloraPlace.y / clamp(uFloraBarkHeight / 1.6, 0.2, 1.0)), uFloraBarkFoot);
  diffuseColor.rgb *= mix(vec3(1.0), vec3(0.42, 0.39, 0.36), floraWet) * mix(0.52, 1.0, floraFoot);
  roughnessFactor = mix(roughnessFactor, 0.96, floraMoss) * mix(1.0, 0.80, floraWet);
  floraWeatherAo = mix(1.0, mix(0.62, 1.0, floraTuft), floraMoss) * mix(0.30, 1.0, floraFoot);
}
`;
const BARK_WEATHER_AO_BODY = /* glsl */ `
#include <aomap_fragment>
reflectedLight.indirectDiffuse *= floraWeatherAo;
reflectedLight.indirectSpecular *= floraWeatherAo;
`;

/** Restore `alphaTest` after Three.js WebGLShadowMap overwrites alphaToCoverage materials to 0.5. */
function preserveShadowCutoff(mesh) {
  if (mesh.userData.floraShadowCutoffHooked) return;
  const prev = mesh.onBeforeShadow;
  mesh.onBeforeShadow = function (...args) {
    if (typeof prev === "function") prev.apply(this, args);
    const shadow = args[5];
    const group = args[6];
    const active = Array.isArray(this.material) ? this.material[group?.materialIndex ?? 0] : this.material;
    if (shadow && active && active.alphaToCoverage && active.alphaTest > 0) {
      shadow.alphaTest = active.alphaTest;
    }
  };
  mesh.userData.floraShadowCutoffHooked = true;
}

/** Whether `material` already has baked moss and root darkening in its colour map at this level. */
function isBakedMaterial(material, bakedNames) {
  if (bakedNames.has(material.name)) return true;
  const mapName = material.map?.name ?? "";
  return mapName.includes(BAKED_MARK);
}

/** Patch `material` to keep its front-facing crown normal on back faces. */
function keepFrontNormal(material) {
  if (material.transparent && material.side === THREE.DoubleSide) {
    // Keep Three.js r188 in a single DOUBLE_SIDED pass so back faces keep the front normal instead of FLIP_SIDED.
    material.forceSinglePass = true;
  }
  chainCompile(material, (shader) => {
    shader.fragmentShader = patchChunk(shader.fragmentShader, "#include <normal_fragment_begin>", KEEP_FRONT_NORMAL_GLSL);
  });
  appendCacheKey(material, `${SHADER_REVISION}-frontnrm`);
}

/** Patch non-metallic foliage, vines, silk and ice with thickness-driven direct-light transmission. */
function addTranslucency(material, uniforms) {
  const isNeutral = material.name === WEBS || material.name === ICE;
  const fallback = isNeutral ? 0.45 : VINE_THICKNESS;
  const tint = isNeutral ? new THREE.Vector3(1.0, 1.0, 1.0) : new THREE.Vector3(1.16, 1.12, 0.34);
  chainCompile(material, (shader) => {
    shader.uniforms.uFloraTranslucency = uniforms.uFloraTranslucency;
    shader.uniforms.uFloraThicknessFallback = { value: fallback };
    shader.uniforms.uFloraTransmitTint = { value: tint };
    shader.fragmentShader = patchChunk(shader.fragmentShader, "#include <lights_physical_pars_fragment>", TRANSMIT_PARS_GLSL);
    shader.fragmentShader = patchChunk(shader.fragmentShader, "#include <roughnessmap_fragment>", TRANSMIT_THICKNESS_GLSL);
  });
  appendCacheKey(material, `${SHADER_REVISION}-transmit`);
}

/** Patch unbaked non-metallic wood with moss, dampness and root-foot darkening from uv2/uv3. */
function addBarkWeather(material, uniforms) {
  chainCompile(material, (shader) => {
    shader.uniforms.uFloraBarkHeight = uniforms.uFloraHeight;
    shader.uniforms.uFloraBarkMoss = uniforms.uFloraBarkMoss;
    shader.uniforms.uFloraBarkDamp = uniforms.uFloraBarkDamp;
    shader.uniforms.uFloraBarkFoot = uniforms.uFloraBarkFoot;
    shader.vertexShader = BARK_WEATHER_VERT_PARS + patchChunk(shader.vertexShader, "#include <begin_vertex>", BARK_WEATHER_VERT_BODY);
    shader.fragmentShader = patchChunk(shader.fragmentShader, "#include <common>", BARK_WEATHER_FRAG_PARS);
    shader.fragmentShader = patchChunk(shader.fragmentShader, "#include <roughnessmap_fragment>", BARK_WEATHER_FRAG_BODY);
    shader.fragmentShader = patchChunk(shader.fragmentShader, "#include <aomap_fragment>", BARK_WEATHER_AO_BODY);
  });
  appendCacheKey(material, `${SHADER_REVISION}-bark`);
}

/** Attach static depth and distance shadow materials with the 38% icicle shadow screen. */
function addIceShadows(mesh, material) {
  if (!(material.alphaTest > 0)) material.alphaTest = ICE_CUTOFF;
  const { map, alphaTest } = material;
  const shadows = [
    new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking, map, alphaTest }),
    new THREE.MeshDistanceMaterial({ map, alphaTest }),
  ];
  for (const shadow of shadows) {
    chainCompile(shadow, (shader) => {
      shader.fragmentShader = patchChunk(shader.fragmentShader, "#include <alphatest_fragment>", ICE_SHADOW_GLSL);
    });
    appendCacheKey(shadow, `${SHADER_REVISION}-ice-shadow`);
  }
  [mesh.customDepthMaterial, mesh.customDistanceMaterial] = shadows;
  preserveShadowCutoff(mesh);
}

/** Apply surface shading (front normals, transmission, bark weather and ice shadows) once per material. */
function prepareSurface(mesh, material, uniforms, context) {
  if (material.name === ICE && !Array.isArray(mesh.material)) addIceShadows(mesh, material);
  if (material.userData?.floraSurfacePrepared) return;
  material.userData = { ...material.userData, floraSurfacePrepared: true };
  const rpg = material.userData?.rpg;
  const wantsFront = rpg?.keepFrontNormal === true || (material.side === THREE.DoubleSide && !STILL.includes(material.name));
  if (material.side === THREE.DoubleSide && wantsFront) keepFrontNormal(material);
  const isMetal = (material.metalness ?? 0) > 0;
  const hasWeather = Boolean(mesh.geometry?.hasAttribute("uv2") && mesh.geometry?.hasAttribute("uv3"));
  if (material.name === WOOD && !isMetal && hasWeather && !isBakedMaterial(material, context.bakedNames)) {
    addBarkWeather(material, uniforms);
  }
  if (!isMetal && !NO_TRANSMIT.includes(material.name)) {
    addTranslucency(material, uniforms);
  }
}

/** Let a web shadow material discard gaps below SILK_CUTOFF and screen threads to 42%. */
function thinShadow(material) {
  chainCompile(material, (shader) => {
    shader.fragmentShader = patchChunk(shader.fragmentShader, "#include <map_fragment>", SILK_GLSL);
  });
  appendCacheKey(material, `${SHADER_REVISION}-silk`);
  return material;
}

/** Whether a non-STILL material is static and needs no wind shader or animated shadow material. */
function isStaticMaterial(material) {
  return STATIC_FINE.includes(material.name) || material.userData?.rpg?.motion === "static";
}

const MAP_CHECKS = [
  ["map", (def) => def.pbrMetallicRoughness?.baseColorTexture],
  ["normalMap", (def) => def.normalTexture],
  ["roughnessMap", (def) => def.pbrMetallicRoughness?.metallicRoughnessTexture],
  ["aoMap", (def) => def.occlusionTexture],
  ["emissiveMap", (def) => def.emissiveTexture],
];

const TEXTURE_SLOTS = [
  "map", "normalMap", "roughnessMap", "metalnessMap", "aoMap", "emissiveMap", "alphaMap",
];

const WRAP_MODES = {
  33071: THREE.ClampToEdgeWrapping,
  33648: THREE.MirroredRepeatWrapping,
  10497: THREE.RepeatWrapping,
};

const FILTER_MODES = {
  9728: THREE.NearestFilter,
  9729: THREE.LinearFilter,
  9984: THREE.NearestMipmapNearestFilter,
  9985: THREE.LinearMipmapNearestFilter,
  9986: THREE.NearestMipmapLinearFilter,
  9987: THREE.LinearMipmapLinearFilter,
};

/** Resolve the glTF image index of `texDef`, including `EXT_texture_webp` sources. */
function textureSourceIndex(texDef) {
  return texDef?.extensions?.EXT_texture_webp?.source ?? texDef?.source;
}

/** Resolve a folder or relative path to an absolute directory URL prefix. */
function resolveFolderPrefix(folder) {
  const origin = typeof location !== "undefined" ? location.href : "http://localhost/";
  try {
    const resolved = new URL(folder || ".", origin);
    resolved.search = "";
    resolved.hash = "";
    return resolved.href.endsWith("/") ? resolved.href : `${resolved.href}/`;
  } catch {
    return folder || "";
  }
}

/** Resolve a glTF image URI to an absolute URL string, or null for embedded/data images. */
function resolveImageUri(parser, uri, fallbackFolder) {
  if (typeof uri !== "string" || uri.length === 0 || uri.startsWith("data:")) return null;
  const base = parser.options?.path || fallbackFolder || ".";
  try {
    const origin = typeof location !== "undefined" ? location.href : "http://localhost/";
    return new URL(uri, new URL(base, origin)).href;
  } catch {
    return `${base}${uri}`;
  }
}

/** Apply glTF sampler wrap and filter modes to a cloned `THREE.Texture`. */
function applyGlTfSampler(texture, texDef, sourceDef, json) {
  texture.flipY = false;
  texture.name = texDef.name || sourceDef.name || sourceDef.uri || "";
  const sampler = (json.samplers || {})[texDef.sampler] || {};
  texture.magFilter = FILTER_MODES[sampler.magFilter] || THREE.LinearFilter;
  texture.minFilter = FILTER_MODES[sampler.minFilter] || THREE.LinearMipmapLinearFilter;
  texture.wrapS = WRAP_MODES[sampler.wrapS] || THREE.RepeatWrapping;
  texture.wrapT = WRAP_MODES[sampler.wrapT] || THREE.RepeatWrapping;
  texture.generateMipmaps = !texture.isCompressedTexture
    && texture.minFilter !== THREE.NearestFilter && texture.minFilter !== THREE.LinearFilter;
}

/** Stable key matching textures that share the same external image and sampler state. */
function textureShareKey(gltf, texture) {
  const { json, associations } = gltf.parser ?? {};
  const index = associations?.get(texture)?.textures;
  if (index === undefined) return null;
  const texDef = json?.textures?.[index];
  const imgDef = json?.images?.[textureSourceIndex(texDef)];
  const uri = typeof imgDef?.uri === "string" && imgDef.uri.length > 0 ? imgDef.uri : null;
  if (!uri) return null;
  return JSON.stringify([
    uri, texture.colorSpace, texture.wrapS, texture.wrapT, texture.magFilter, texture.minFilter,
    texture.flipY, texture.generateMipmaps, texture.channel,
    texture.offset?.x ?? 0, texture.offset?.y ?? 0, texture.repeat?.x ?? 1, texture.repeat?.y ?? 1,
    texture.rotation ?? 0, texture.center?.x ?? 0, texture.center?.y ?? 0,
  ]);
}

/** Share identical textures across levels without merging differing samplers or embedded images. */
function shareTextures(gltf, shared) {
  const discarded = new Set();
  const keptMap = new Map();
  gltf.scene.traverse((node) => {
    const mats = Array.isArray(node.material) ? node.material : node.material ? [node.material] : [];
    for (const material of mats) {
      for (const slot of TEXTURE_SLOTS) {
        const texture = material[slot];
        if (!texture?.isTexture) continue;
        if (keptMap.has(texture)) { material[slot] = keptMap.get(texture); continue; }
        const key = textureShareKey(gltf, texture);
        if (!key) continue;
        if (!shared.has(key)) { shared.set(key, texture); continue; }
        const kept = shared.get(key);
        if (kept === texture) continue;
        keptMap.set(texture, kept);
        material[slot] = kept;
        discarded.add(texture);
      }
    }
  });
  for (const texture of discarded) texture.dispose();
}

/** Fail loudly if GLTFLoader returned null for any texture declared in the GLB JSON. */
function validateLoadedTextures(gltf, level) {
  const { json, associations } = gltf.parser ?? {};
  const matsJson = json?.materials;
  if (!Array.isArray(matsJson) || !associations) return;
  gltf.scene.traverse((node) => {
    if (!node.isMesh) return;
    const mats = Array.isArray(node.material) ? node.material : node.material ? [node.material] : [];
    for (const material of mats) {
      const matIdx = associations.get(material)?.materials;
      if (matIdx === undefined) continue;
      const def = matsJson[matIdx];
      if (!def) continue;
      for (const [slot, readRef] of MAP_CHECKS) {
        const ref = readRef(def);
        if (ref === undefined || material[slot]) continue;
        const texDef = json.textures?.[ref.index];
        const uri = json.images?.[textureSourceIndex(texDef)]?.uri ?? `texture#${ref.index}`;
        throw new Error(`lod${level}.glb material "${material.name || matIdx}" failed to load ${slot} (${uri})`);
      }
    }
  });
}

/**
 * Register a uniquely named scoped GLTFLoader plugin that decodes each external texture URI once per load.
 * Does not close shared ImageBitmaps directly so concurrent loads and THREE.Cache never see detached bitmaps.
 */
function installImageCache(loader, folder) {
  if (typeof loader?.register !== "function" || typeof loader?.unregister !== "function") {
    return () => {};
  }
  const suffix = typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
    ? crypto.randomUUID()
    : `${Date.now()}_${Math.random().toString(36).slice(2)}`;
  const pluginName = `FLORA_SHARED_IMAGE_CACHE_${suffix}`;
  const sources = new Map();
  const folderPrefix = resolveFolderPrefix(folder);
  const callback = (parser) => ({
    name: pluginName,
    loadTexture(textureIndex) {
      const json = parser.json;
      const texDef = json?.textures?.[textureIndex];
      const sourceIndex = textureSourceIndex(texDef);
      const sourceDef = json?.images?.[sourceIndex];
      const resolved = resolveImageUri(parser, sourceDef?.uri, folder);
      if (!resolved || !resolved.startsWith(folderPrefix)) return null;
      const cacheKey = `${sourceDef.uri}:${texDef.sampler}`;
      if (parser.textureCache[cacheKey]) return parser.textureCache[cacheKey];
      const handler = parser.options?.manager?.getHandler(sourceDef.uri);
      const imageLoader = handler ?? parser.textureLoader;
      if (!sources.has(resolved)) {
        sources.set(resolved, parser.loadImageSource(sourceIndex, imageLoader));
      }
      const promise = sources.get(resolved).then((base) => {
        const texture = base.clone();
        applyGlTfSampler(texture, texDef, sourceDef, json);
        parser.associations.set(texture, { textures: textureIndex });
        return texture;
      }).catch(() => null);
      parser.textureCache[cacheKey] = promise;
      return promise;
    },
  });
  loader.register(callback);
  return () => loader.unregister(callback);
}

/** Snapshot every geometry, material, texture and InstancedMesh owned by `scenes` at load time. */
function snapshotOwnedResources(scenes) {
  const geometries = new Set();
  const materials = new Set();
  const textures = new Set();
  const instanced = new Set();
  const addMaterial = (mat) => {
    if (!mat || materials.has(mat)) return;
    materials.add(mat);
    for (const slot of TEXTURE_SLOTS) {
      const tex = mat[slot];
      if (tex?.isTexture) textures.add(tex);
    }
  };
  for (const scene of scenes) {
    scene?.traverse?.((node) => {
      if (node.isInstancedMesh) instanced.add(node);
      if (node.geometry?.isBufferGeometry) geometries.add(node.geometry);
      const mats = Array.isArray(node.material) ? node.material : node.material ? [node.material] : [];
      for (const mat of mats) addMaterial(mat);
      if (node.customDepthMaterial) addMaterial(node.customDepthMaterial);
      if (node.customDistanceMaterial) addMaterial(node.customDistanceMaterial);
    });
  }
  return { geometries, materials, textures, instanced };
}

/** Dispose every snapshotted GPU resource exactly once without detaching bitmaps shared with other loads. */
function disposeSnapshot(snapshot) {
  if (!snapshot) return;
  for (const texture of snapshot.textures) texture.dispose();
  for (const material of snapshot.materials) material.dispose();
  for (const geometry of snapshot.geometries) geometry.dispose();
  for (const mesh of snapshot.instanced) mesh.dispose();
  snapshot.textures.clear();
  snapshot.materials.clear();
  snapshot.geometries.clear();
  snapshot.instanced.clear();
}

const MAX_TIMEOUT_MS = 2147483647;

function makeAbortError(reason) {
  if (reason instanceof Error) return reason;
  const err = new Error(typeof reason === "string" ? reason : "Flora tree load aborted");
  err.name = "AbortError";
  return err;
}

/** Strip query/fragment and ensure a trailing slash for non-empty paths. */
function cleanFolder(raw) {
  const stripped = raw.split(/[?#]/, 1)[0];
  return stripped === "" || stripped.endsWith("/") ? stripped : `${stripped}/`;
}

/** Resolve separate GLB and collider folder prefixes so `loader.path` is never prepended twice. */
function resolveFolders(baseUrl, loaderPath) {
  const hasLoaderPath = typeof loaderPath === "string" && loaderPath.length > 0;
  const baseLoader = hasLoaderPath ? cleanFolder(loaderPath) : "";
  if (baseUrl instanceof URL) {
    const clean = new URL(baseUrl.href);
    clean.search = "";
    clean.hash = "";
    const href = clean.href.endsWith("/") ? clean.href : `${clean.href}/`;
    return { glbFolder: href, colliderFolder: href };
  }
  const raw = cleanFolder(String(baseUrl));
  if (raw === "") {
    return { glbFolder: "", colliderFolder: baseLoader };
  }
  const isAbsolute = /^(?:[a-z][a-z0-9+.-]*:|\/)/i.test(raw);
  const colliderFolder = !isAbsolute && baseLoader ? `${baseLoader}${raw}` : raw;
  return { glbFolder: raw, colliderFolder };
}

/** Validate `options` and normalize `baseUrl` before issuing any network requests. */
function normalizeOptions(baseUrl, options, loaderPath) {
  const {
    wind = 1,
    direction = Math.atan2(0.51, 0.86),
    distances = DISTANCES,
    translucency = 0.35,
    barkMoss = 1,
    barkDampness = 1,
    signal,
    timeout,
  } = options ?? {};
  if (!Number.isFinite(wind)) throw new RangeError(`options.wind must be finite, got ${wind}`);
  if (!Number.isFinite(direction)) throw new RangeError(`options.direction must be finite, got ${direction}`);
  if (!Number.isFinite(translucency) || translucency < 0) throw new RangeError(`options.translucency must be >= 0, got ${translucency}`);
  if (!Number.isFinite(barkMoss) || barkMoss < 0) throw new RangeError(`options.barkMoss must be >= 0, got ${barkMoss}`);
  if (!Number.isFinite(barkDampness) || barkDampness < 0 || barkDampness > 1) {
    throw new RangeError(`options.barkDampness must be in [0, 1], got ${barkDampness}`);
  }
  if (!Array.isArray(distances) || distances.length !== DISTANCES.length) {
    throw new RangeError(`options.distances must have ${DISTANCES.length} entries`);
  }
  const copiedDistances = [...distances];
  for (let i = 0; i < copiedDistances.length; i++) {
    const value = copiedDistances[i];
    if (!Number.isFinite(value) || value < 0) throw new RangeError(`options.distances[${i}] must be a non-negative finite number`);
    if (i === 0 && value !== 0) throw new RangeError("options.distances[0] must be 0");
    if (i > 0 && value <= copiedDistances[i - 1]) throw new RangeError("options.distances must be strictly increasing");
  }
  if (timeout !== undefined && (!Number.isFinite(timeout) || timeout <= 0 || timeout > MAX_TIMEOUT_MS)) {
    throw new RangeError(`options.timeout must be in (0, ${MAX_TIMEOUT_MS}], got ${timeout}`);
  }
  const { glbFolder, colliderFolder } = resolveFolders(baseUrl, loaderPath);
  return { wind, direction, distances: copiedDistances, translucency, barkMoss, barkDampness, signal, timeout, glbFolder, colliderFolder };
}

/** Combine an optional caller AbortSignal and an optional timeout into one abort controller. */
function createLoadSignal(signal, timeout) {
  if (signal?.aborted) throw makeAbortError(signal.reason);
  const controller = new AbortController();
  const cleanups = [];
  if (signal) {
    const onAbort = () => controller.abort(makeAbortError(signal.reason));
    signal.addEventListener("abort", onAbort, { once: true });
    cleanups.push(() => signal.removeEventListener("abort", onAbort));
  }
  if (timeout !== undefined) {
    const id = setTimeout(() => controller.abort(new Error(`Flora tree load timed out after ${timeout}ms`)), timeout);
    cleanups.push(() => clearTimeout(id));
  }
  return {
    signal: controller.signal,
    abort: (reason) => controller.abort(reason),
    cleanup: () => { for (const fn of cleanups) fn(); },
  };
}

/** Race `promise` against `abortSignal`, attaching handlers first so synchronous aborts never leak unhandled rejections. */
function raceAbort(promise, abortSignal) {
  if (!abortSignal) return promise;
  return new Promise((resolve, reject) => {
    let settled = false;
    const finish = (fn, value) => {
      if (settled) return;
      settled = true;
      abortSignal.removeEventListener("abort", onAbort);
      fn(value);
    };
    const onAbort = () => finish(reject, makeAbortError(abortSignal.reason));
    promise.then(
      (value) => finish(resolve, value),
      (error) => finish(reject, error),
    );
    if (abortSignal.aborted) {
      onAbort();
    } else {
      abortSignal.addEventListener("abort", onAbort, { once: true });
    }
  });
}

/** Validate the parsed JSON of `colliders.json`, including plant species/seed identity and segment length. */
function validateColliders(data, url) {
  if (!data || typeof data !== "object" || data.format !== "flora-colliders" || data.version !== 1) {
    throw new Error(`${url}: invalid flora-colliders header`);
  }
  if (typeof data.species !== "string" || data.species.length === 0 || !Number.isInteger(data.seed)) {
    throw new Error(`${url}: expected non-empty species and integer seed`);
  }
  if (PLANT_NAME) {
    const seedMatch = /_s(\d+)$/.exec(PLANT_NAME);
    if (!PLANT_NAME.startsWith(data.species) || (seedMatch && Number(seedMatch[1]) !== data.seed)) {
      throw new Error(`${url}: collider identity (${data.species}, seed ${data.seed}) does not match ${PLANT_NAME}`);
    }
  }
  if (data.units !== "meters" || data.up !== "+Y" || !Array.isArray(data.capsules)) {
    throw new Error(`${url}: expected meters/+Y capsules array`);
  }
  const isPoint = (p) => Array.isArray(p) && p.length === 3 && p.every(Number.isFinite);
  for (const cap of data.capsules) {
    if (!cap || !isPoint(cap.a) || !isPoint(cap.b) || !Number.isFinite(cap.radiusA) || !Number.isFinite(cap.radiusB)
      || cap.radiusA <= 0 || cap.radiusB <= 0 || (cap.role !== "trunk" && cap.role !== "bough")) {
      throw new Error(`${url}: invalid capsule entry`);
    }
    const len = Math.hypot(cap.b[0] - cap.a[0], cap.b[1] - cap.a[1], cap.b[2] - cap.a[2]);
    if (!(len > 1e-6)) throw new Error(`${url}: capsule segment must have positive length`);
  }
  return data.capsules;
}

async function loadColliders(folder, abortSignal) {
  if (!COLLIDERS) return [];
  const url = folder + COLLIDERS;
  const reply = await fetch(url, abortSignal ? { signal: abortSignal } : undefined);
  if (!reply.ok) throw new Error(`${url}: HTTP ${reply.status}`);
  return validateColliders(await reply.json(), url);
}


/** Prepare a single non-array material on `mesh`. */
function prepareSingleMaterial(mesh, material, uniforms, context) {
  prepareSurface(mesh, material, uniforms, context);
  if (STILL.includes(material.name)) return;
  if (material.name === ICE) {
    material.alphaToCoverage = true;
    return;
  }
  if (FINE.includes(material.name)) material.alphaToCoverage = true;
  if (material.alphaToCoverage && material.alphaTest > 0) preserveShadowCutoff(mesh);
  if (isStaticMaterial(material)) return;
  expandWindBounds(mesh.geometry, context.height);
  addWind(material, uniforms);
  const { map, alphaTest } = material;
  const shadows = [
    new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking, map, alphaTest }),
    new THREE.MeshDistanceMaterial({ map, alphaTest }),
  ];
  for (const shadow of shadows) {
    addWind(shadow, uniforms);
    if (material.name === WEBS) thinShadow(shadow);
  }
  [mesh.customDepthMaterial, mesh.customDistanceMaterial] = shadows;
}

/** Prepare a multi-material mesh, delegating singletons and rejecting mixed shadow-shader combinations. */
function prepareMultiMaterialMesh(mesh, materials, uniforms, context) {
  const active = materials.filter(Boolean);
  if (active.length === 0) return;
  if (active.length === 1) {
    if (active[0].name === ICE) addIceShadows(mesh, active[0]);
    prepareSingleMaterial(mesh, active[0], uniforms, context);
    return;
  }
  const kindOf = (m) => {
    if (m.name === ICE) return "ice";
    if (m.name === WEBS) return "web";
    return STILL.includes(m.name) || isStaticMaterial(m) ? "static" : "moving";
  };
  const kinds = new Set(active.map(kindOf));
  if (kinds.size > 1 || kinds.has("ice")) {
    throw new Error("Flora Three.js kit requires separate meshes when mixing static, moving, silk or ice materials");
  }
  for (const part of active) {
    prepareSurface(mesh, part, uniforms, context);
    if (FINE.includes(part.name)) part.alphaToCoverage = true;
    if (part.alphaToCoverage && part.alphaTest > 0) preserveShadowCutoff(mesh);
    if (kinds.has("moving") || kinds.has("web")) addWind(part, uniforms);
  }
  if (kinds.has("static")) return;
  expandWindBounds(mesh.geometry, context.height);
  const [first] = active;
  const shadows = [
    new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking, map: first.map, alphaTest: first.alphaTest }),
    new THREE.MeshDistanceMaterial({ map: first.map, alphaTest: first.alphaTest }),
  ];
  for (const shadow of shadows) {
    addWind(shadow, uniforms);
    if (kinds.has("web")) thinShadow(shadow);
  }
  [mesh.customDepthMaterial, mesh.customDistanceMaterial] = shadows;
}

/** Configure shadows, surface shaders and wind displacement on `mesh`. */
function prepareMesh(mesh, uniforms, context) {
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  const { material } = mesh;
  if (!material) return;
  if (Array.isArray(material)) {
    prepareMultiMaterialMesh(mesh, material, uniforms, context);
    return;
  }
  prepareSingleMaterial(mesh, material, uniforms, context);
}

/** Attach metadata, wind controls and idempotent disposal onto `tree`. */
function attachTreeApi(tree, uniforms, snapshot, settings) {
  tree.userData.flora = Object.freeze({
    name: PLANT_NAME,
    height: HEIGHT,
    irlScale: IRL_SCALE,
    distances: [...settings.distances],
    hasColliders: COLLIDERS !== null,
  });
  tree.setWind = (strength, towards) => {
    if (!Number.isFinite(strength)) throw new RangeError(`wind strength must be finite, got ${strength}`);
    if (towards !== undefined && !Number.isFinite(towards)) {
      throw new RangeError(`wind direction must be finite, got ${towards}`);
    }
    uniforms.uFloraWind.value = strength;
    if (towards !== undefined) uniforms.uFloraHeading.value.set(Math.cos(towards), 0, Math.sin(towards));
  };
  tree.update = (seconds) => {
    if (!Number.isFinite(seconds)) throw new RangeError(`time in seconds must be finite, got ${seconds}`);
    uniforms.uFloraTime.value = seconds;
  };
  let isDisposed = false;
  tree.dispose = () => {
    if (isDisposed) return;
    isDisposed = true;
    disposeSnapshot(snapshot);
    tree.dispatchEvent({ type: "dispose" });
  };
  tree.setWind(settings.wind, settings.direction);
  return tree;
}

/** Build the loaded tree group with LOD levels, shared textures and owned-resource snapshot. */
function buildTree(files, colliders, settings) {
  const uniforms = {
    uFloraTime: { value: 0 },
    uFloraWind: { value: settings.wind },
    uFloraHeight: { value: HEIGHT },
    uFloraHeading: { value: new THREE.Vector3() },
    uFloraTranslucency: { value: settings.translucency },
    uFloraBarkMoss: { value: settings.barkMoss },
    uFloraBarkDamp: { value: settings.barkDampness },
    uFloraBarkFoot: { value: 1 },
  };
  const lod = new THREE.LOD();
  const shared = new Map();
  const scenes = [];
  files.forEach((gltf, level) => {
    shareTextures(gltf, shared);
    const bakedNames = new Set(BAKED_LEVELS[level] ?? []);
    const context = { height: HEIGHT, bakedNames };
    gltf.scene.traverse((node) => {
      if (node.isMesh) prepareMesh(node, uniforms, context);
    });
    gltf.scene.visible = level === 0;
    lod.addLevel(gltf.scene, settings.distances[level], HYSTERESIS);
    scenes.push(gltf.scene);
  });
  const snapshot = snapshotOwnedResources(scenes);
  // The renderer calls `update(camera)` on THREE.LOD itself, so the plant's `update(seconds)` lives on an outer group.
  const tree = new THREE.Group();
  tree.add(lod);
  tree.lod = lod;
  tree.colliders = colliders;
  return attachTreeApi(tree, uniforms, snapshot, settings);
}

/**
 * Load the plant from `baseUrl` (defaults to this module's folder) using `loader` (a GLTFLoader).
 *
 * `options.wind` sets wind strength (default 1), `options.direction` sets heading in radians (0 is +X, π / 2 is +Z),
 * `options.distances` sets LOD start distances in metres, `options.signal` cancels loading, and `options.timeout` sets
 * a load timeout in milliseconds.
 *
 * Returns a THREE.Group with `lod`, `colliders`, `userData.flora`, `setWind(strength, direction)`, `update(seconds)`
 * and `dispose()`.
 */
export async function loadFloraTree(loader, baseUrl = new URL(".", import.meta.url).href, options = {}) {
  const settings = normalizeOptions(baseUrl, options, loader?.path);
  const { signal: abortSignal, abort: abortLoad, cleanup: cleanupSignal } = createLoadSignal(settings.signal, settings.timeout);
  const uninstallCache = installImageCache(loader, settings.colliderFolder);
  const loadedScenes = [];
  let isFailed = false;
  const loadLevel = (level) =>
    Promise.resolve().then(() => loader.loadAsync(`${settings.glbFolder}lod${level}.glb`)).then((gltf) => {
      if (isFailed || abortSignal.aborted) {
        disposeSnapshot(snapshotOwnedResources([gltf.scene]));
        throw makeAbortError(abortSignal.reason);
      }
      loadedScenes.push(gltf.scene);
      validateLoadedTextures(gltf, level);
      return gltf;
    });
  try {
    const [colliders, ...files] = await raceAbort(
      Promise.all([loadColliders(settings.colliderFolder, abortSignal), ...DISTANCES.map((_, level) => loadLevel(level))]),
      abortSignal,
    );
    return buildTree(files, colliders, settings);
  } catch (error) {
    isFailed = true;
    abortLoad(error);
    disposeSnapshot(snapshotOwnedResources(loadedScenes));
    throw error;
  } finally {
    uninstallCache();
    cleanupSignal();
  }
}
