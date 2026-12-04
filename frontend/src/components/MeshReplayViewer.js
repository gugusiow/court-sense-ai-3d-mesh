import { Component, Suspense, useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame, useLoader, useThree } from "@react-three/fiber";
import { Line, OrbitControls } from "@react-three/drei";
import {
  Box3,
  BufferAttribute,
  BufferGeometry,
  DoubleSide,
  Vector3,
} from "three";
import { GLTFLoader, OBJLoader, PLYLoader } from "three-stdlib";

const MESH_FRAME_HEIGHT = 1.7;
const FALLBACK_CAMERA = { position: [0, 0, 3.2], fov: 40 };

const FIXED_CAMERA_PRESETS = {
  side: { label: "Side", position: [3.2, 0.25, 0] },
  front: { label: "Front", position: [0, 0.25, 3.2] },
  "45": { label: "45°", position: [2.25, 0.45, 2.25] },
};

const CAMERA_MODES = [
  { id: "fixed", label: "Fixed Angle" },
  { id: "freeze_rotate", label: "Freeze & Rotate" },
  { id: "orbit", label: "Camera Orbit" },
];

const PLAYBACK_SPEEDS = [0.25, 0.5, 1];

const PHASE_META = {
  load: { label: "Load", color: "#38bdf8" },
  lift: { label: "Lift", color: "#a855f7" },
  release: { label: "Release", color: "#f97316" },
  follow_through: { label: "Follow-through", color: "#22c55e" },
};

const STANDARD_BONE_PAIRS = [
  ["head", "neck"],
  ["nose", "neck"],
  ["left_eye", "nose"],
  ["right_eye", "nose"],
  ["left_ear", "left_eye"],
  ["right_ear", "right_eye"],
  ["neck", "thorax"],
  ["neck", "chest"],
  ["thorax", "spine"],
  ["chest", "spine"],
  ["spine", "pelvis"],
  ["spine", "hips"],
  ["spine", "mid_hip"],
  ["neck", "pelvis"],
  ["neck", "left_shoulder"],
  ["neck", "right_shoulder"],
  ["thorax", "left_shoulder"],
  ["thorax", "right_shoulder"],
  ["left_shoulder", "right_shoulder"],
  ["left_shoulder", "left_elbow"],
  ["left_elbow", "left_wrist"],
  ["left_wrist", "left_hand"],
  ["right_shoulder", "right_elbow"],
  ["right_elbow", "right_wrist"],
  ["right_wrist", "right_hand"],
  ["pelvis", "left_hip"],
  ["pelvis", "right_hip"],
  ["hips", "left_hip"],
  ["hips", "right_hip"],
  ["mid_hip", "left_hip"],
  ["mid_hip", "right_hip"],
  ["left_hip", "right_hip"],
  ["left_hip", "left_knee"],
  ["left_knee", "left_ankle"],
  ["left_ankle", "left_foot"],
  ["left_ankle", "left_heel"],
  ["left_ankle", "left_toe"],
  ["right_hip", "right_knee"],
  ["right_knee", "right_ankle"],
  ["right_ankle", "right_foot"],
  ["right_ankle", "right_heel"],
  ["right_ankle", "right_toe"],
  ["shoulder", "elbow"],
  ["elbow", "wrist"],
];

function isValidVec3(point) {
  return (
    Array.isArray(point) &&
    point.length >= 3 &&
    Number.isFinite(point[0]) &&
    Number.isFinite(point[1]) &&
    Number.isFinite(point[2])
  );
}

function normalizeJointName(name) {
  return String(name || "")
    .trim()
    .toLowerCase()
    .replace(/([a-z])([A-Z])/g, "$1_$2")
    .replace(/[\s-]+/g, "_")
    .replace(/^l_/, "left_")
    .replace(/^r_/, "right_");
}

function resolveBonePairs(jointNames) {
  if (!Array.isArray(jointNames) || jointNames.length < 2) return [];
  const indexByName = new Map();
  jointNames.forEach((rawName, idx) => {
    const normalized = normalizeJointName(rawName);
    if (normalized && !indexByName.has(normalized)) {
      indexByName.set(normalized, idx);
    }
  });

  const pairs = [];
  const seen = new Set();
  for (const [aName, bName] of STANDARD_BONE_PAIRS) {
    const a = indexByName.get(aName);
    const b = indexByName.get(bName);
    if (a !== undefined && b !== undefined && a !== b) {
      const key = a < b ? `${a}:${b}` : `${b}:${a}`;
      if (!seen.has(key)) {
        seen.add(key);
        pairs.push([a, b]);
      }
    }
  }

  if (pairs.length > 0) return pairs;

  for (let i = 0; i < jointNames.length - 1; i += 1) {
    pairs.push([i, i + 1]);
  }
  return pairs;
}

function findNearestFrameIndex(timestamps, targetTime) {
  if (!Array.isArray(timestamps) || timestamps.length === 0) return 0;
  if (timestamps.length === 1 || targetTime <= timestamps[0]) return 0;
  const last = timestamps.length - 1;
  if (targetTime >= timestamps[last]) return last;

  let lo = 0;
  let hi = last;
  while (lo <= hi) {
    const mid = Math.floor((lo + hi) / 2);
    if (timestamps[mid] === targetTime) return mid;
    if (timestamps[mid] < targetTime) {
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  const leftDiff = Math.abs(timestamps[hi] - targetTime);
  const rightDiff = Math.abs(timestamps[lo] - targetTime);
  return leftDiff <= rightDiff ? hi : lo;
}

function computeSceneTransform(meshPayload) {
  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;

  const includePoint = (pt) => {
    if (!isValidVec3(pt)) return;
    if (pt[0] < minX) minX = pt[0];
    if (pt[1] < minY) minY = pt[1];
    if (pt[2] < minZ) minZ = pt[2];
    if (pt[0] > maxX) maxX = pt[0];
    if (pt[1] > maxY) maxY = pt[1];
    if (pt[2] > maxZ) maxZ = pt[2];
  };

  if (Array.isArray(meshPayload?.joints)) {
    for (const frame of meshPayload.joints) {
      if (!Array.isArray(frame)) continue;
      for (const joint of frame) includePoint(joint);
    }
  }

  if (Array.isArray(meshPayload?.vertices) && Array.isArray(meshPayload.vertices[0])) {
    for (const vertex of meshPayload.vertices[0]) includePoint(vertex);
  }

  if (!Number.isFinite(minX) && Array.isArray(meshPayload?.ball_positions)) {
    for (const pos of meshPayload.ball_positions) includePoint(pos);
  }

  if (!Number.isFinite(minX)) {
    return { center: [0, 0, 0], scale: 1 };
  }

  const cx = (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;
  const cz = (minZ + maxZ) / 2;
  const height = Math.max(maxY - minY, 0.4);
  const scale = MESH_FRAME_HEIGHT / height;
  return { center: [-cx, -cy, -cz], scale };
}

class MeshBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { failed: false };
  }

  static getDerivedStateFromError() {
    return { failed: true };
  }

  render() {
    if (this.state.failed) {
      return (
        <p>
          Put your mesh at frontend/public{this.props.fallbackUrl || "/demo/mesh.ply"}, or run an analysis with 3D mesh output.
        </p>
      );
    }
    return this.props.children;
  }
}

function PlyBody({ url }) {
  const source = useLoader(PLYLoader, url);
  const fitted = useMemo(() => {
    if (!source) return null;
    const geometry = source.clone();
    geometry.computeVertexNormals();
    geometry.computeBoundingBox();
    const box = geometry.boundingBox;
    const height = Math.max(box.max.y - box.min.y, 0.001);
    geometry.translate(
      -((box.min.x + box.max.x) / 2),
      -((box.min.y + box.max.y) / 2),
      -((box.min.z + box.max.z) / 2)
    );
    return { geometry, scale: MESH_FRAME_HEIGHT / height };
  }, [source]);

  if (!fitted) return null;
  return (
    <mesh geometry={fitted.geometry} scale={fitted.scale}>
      <meshStandardMaterial color="#f4f1de" roughness={0.55} metalness={0.05} />
    </mesh>
  );
}

function fittedObject(source) {
  const clone = source.clone(true);
  clone.position.set(0, 0, 0);
  clone.rotation.set(0, 0, 0);
  clone.scale.set(1, 1, 1);
  clone.updateMatrixWorld(true);
  const box = new Box3().setFromObject(clone);
  const size = box.getSize(new Vector3());
  const center = box.getCenter(new Vector3());
  clone.position.sub(center);
  const height = Math.max(size.y, 0.001);
  clone.scale.setScalar(MESH_FRAME_HEIGHT / height);
  return clone;
}

function ObjBody({ url }) {
  const source = useLoader(OBJLoader, url);
  const fitted = useMemo(() => (source ? fittedObject(source) : null), [source]);
  if (!fitted) return null;
  return <primitive object={fitted} />;
}

function GltfBody({ url }) {
  const loaded = useLoader(GLTFLoader, url);
  const fitted = useMemo(() => (loaded?.scene ? fittedObject(loaded.scene) : null), [loaded]);
  if (!fitted) return null;
  return <primitive object={fitted} />;
}

function FallbackMesh({ url }) {
  const ext = (url || "/demo/mesh.ply").split(".").pop().toLowerCase();
  if (ext === "obj") return <ObjBody url={url} />;
  if (ext === "glb" || ext === "gltf") return <GltfBody url={url} />;
  return <PlyBody url={url} />;
}

function AnimatedHumanMesh({ vertices, faces, frameIndex }) {
  const vertexCount = vertices[0]?.length || 0;

  const geometry = useMemo(() => {
    const geom = new BufferGeometry();
    const positions = new Float32Array(vertexCount * 3);
    geom.setAttribute("position", new BufferAttribute(positions, 3));

    const flatIndices = [];
    for (const face of faces) {
      if (!Array.isArray(face) || face.length < 3) continue;
      for (let i = 1; i < face.length - 1; i += 1) {
        flatIndices.push(face[0], face[i], face[i + 1]);
      }
    }
    geom.setIndex(flatIndices);
    return geom;
  }, [vertexCount, faces]);

  useEffect(() => () => geometry.dispose(), [geometry]);

  useEffect(() => {
    const frameVerts = vertices[Math.min(frameIndex, vertices.length - 1)];
    if (!Array.isArray(frameVerts)) return;
    const posAttr = geometry.getAttribute("position");
    const arr = posAttr.array;
    const count = Math.min(frameVerts.length, vertexCount);
    for (let i = 0; i < count; i += 1) {
      const v = frameVerts[i];
      const base = i * 3;
      if (isValidVec3(v)) {
        arr[base] = v[0];
        arr[base + 1] = v[1];
        arr[base + 2] = v[2];
      } else {
        arr[base] = 0;
        arr[base + 1] = 0;
        arr[base + 2] = 0;
      }
    }
    posAttr.needsUpdate = true;
    geometry.computeVertexNormals();
    geometry.computeBoundingSphere();
  }, [geometry, vertices, frameIndex, vertexCount]);

  return (
    <mesh geometry={geometry} frustumCulled={false}>
      <meshStandardMaterial color="#f4f1de" roughness={0.52} metalness={0.05} side={DoubleSide} />
    </mesh>
  );
}

function AnimatedSkeleton({ joints, jointNames, bonePairs, frameIndex }) {
  const frameJoints = joints[frameIndex] || [];

  const boneGeometry = useMemo(() => {
    const geom = new BufferGeometry();
    const arr = new Float32Array(Math.max(bonePairs.length, 1) * 6);
    geom.setAttribute("position", new BufferAttribute(arr, 3));
    return geom;
  }, [bonePairs.length]);

  useEffect(() => () => boneGeometry.dispose(), [boneGeometry]);

  useEffect(() => {
    const posAttr = boneGeometry.getAttribute("position");
    const arr = posAttr.array;
    let written = 0;
    for (const [aIdx, bIdx] of bonePairs) {
      const a = frameJoints[aIdx];
      const b = frameJoints[bIdx];
      if (!isValidVec3(a) || !isValidVec3(b)) continue;
      const offset = written * 6;
      arr[offset] = a[0];
      arr[offset + 1] = a[1];
      arr[offset + 2] = a[2];
      arr[offset + 3] = b[0];
      arr[offset + 4] = b[1];
      arr[offset + 5] = b[2];
      written += 1;
    }
    posAttr.needsUpdate = true;
    boneGeometry.setDrawRange(0, written * 2);
    boneGeometry.computeBoundingSphere();
  }, [boneGeometry, bonePairs, frameJoints]);

  return (
    <group>
      {bonePairs.length > 0 ? (
        <lineSegments geometry={boneGeometry} frustumCulled={false}>
          <lineBasicMaterial color="#38bdf8" />
        </lineSegments>
      ) : null}
      {frameJoints.map((pt, idx) => {
        if (!isValidVec3(pt)) return null;
        const name = normalizeJointName(jointNames?.[idx]);
        const isArmJoint =
          name.includes("shoulder") || name.includes("elbow") || name.includes("wrist") || name.includes("hand");
        return (
          <mesh key={jointNames?.[idx] || idx} position={[pt[0], pt[1], pt[2]]}>
            <sphereGeometry args={[0.026, 14, 14]} />
            <meshStandardMaterial
              color={isArmJoint ? "#f97316" : "#7dd3fc"}
              emissive={isArmJoint ? "#7c2d12" : "#0c4a6e"}
              emissiveIntensity={0.35}
            />
          </mesh>
        );
      })}
    </group>
  );
}

function BallOverlay({ ballPositions, ballReleaseIndex, frameIndex }) {
  const trajectorySegments = useMemo(() => {
    if (!Array.isArray(ballPositions)) return [];
    const segments = [];
    let current = [];
    for (const pos of ballPositions) {
      if (isValidVec3(pos)) {
        current.push([pos[0], pos[1], pos[2]]);
      } else if (current.length >= 2) {
        segments.push(current);
        current = [];
      } else {
        current = [];
      }
    }
    if (current.length >= 2) segments.push(current);
    return segments;
  }, [ballPositions]);

  const currentBall = Array.isArray(ballPositions) ? ballPositions[frameIndex] : null;
  const releasePoint =
    ballReleaseIndex != null && Array.isArray(ballPositions) ? ballPositions[ballReleaseIndex] : null;

  return (
    <group>
      {trajectorySegments.map((segment, idx) => (
        <Line key={idx} points={segment} color="#fb923c" lineWidth={2.5} transparent opacity={0.85} />
      ))}
      {isValidVec3(releasePoint) ? (
        <group position={[releasePoint[0], releasePoint[1], releasePoint[2]]}>
          <mesh>
            <sphereGeometry args={[0.055, 16, 16]} />
            <meshStandardMaterial color="#facc15" emissive="#eab308" emissiveIntensity={0.9} />
          </mesh>
          <mesh rotation={[Math.PI / 2, 0, 0]}>
            <torusGeometry args={[0.14, 0.014, 10, 28]} />
            <meshStandardMaterial color="#facc15" emissive="#f59e0b" emissiveIntensity={0.7} />
          </mesh>
        </group>
      ) : null}
      {isValidVec3(currentBall) ? (
        <mesh position={[currentBall[0], currentBall[1], currentBall[2]]}>
          <sphereGeometry args={[0.11, 20, 20]} />
          <meshStandardMaterial color="#f97316" roughness={0.42} metalness={0.05} />
        </mesh>
      ) : null}
    </group>
  );
}

function CameraRig({ cameraMode, fixedPreset }) {
  const { camera } = useThree();
  const orbitAngleRef = useRef(0);

  useEffect(() => {
    if (cameraMode !== "fixed") return;
    const preset = FIXED_CAMERA_PRESETS[fixedPreset] || FIXED_CAMERA_PRESETS.side;
    camera.up.set(0, 1, 0);
    camera.position.set(preset.position[0], preset.position[1], preset.position[2]);
    camera.lookAt(0, 0, 0);
  }, [camera, cameraMode, fixedPreset]);

  useFrame((_, delta) => {
    if (cameraMode !== "orbit") return;
    orbitAngleRef.current = (orbitAngleRef.current + delta * 0.65) % (Math.PI * 2);
    const radius = 3.2;
    camera.up.set(0, 1, 0);
    camera.position.set(
      Math.sin(orbitAngleRef.current) * radius,
      0.45,
      Math.cos(orbitAngleRef.current) * radius
    );
    camera.lookAt(0, 0, 0);
  });

  if (cameraMode === "freeze_rotate") {
    return <OrbitControls target={[0, 0, 0]} enablePan enableZoom enableRotate />;
  }
  return null;
}

function MeshReplayViewer({
  meshPayload,
  currentTime = 0,
  onTimeChange,
  fallbackMeshUrl = "/demo/mesh.ply",
}) {
  const timestamps = useMemo(
    () => (Array.isArray(meshPayload?.timestamps_s) ? meshPayload.timestamps_s : []),
    [meshPayload]
  );
  const hasDynamicData = timestamps.length > 0;

  const hasMesh = Boolean(
    Array.isArray(meshPayload?.vertices) &&
      meshPayload.vertices.length > 0 &&
      Array.isArray(meshPayload.vertices[0]) &&
      meshPayload.vertices[0].length > 0 &&
      Array.isArray(meshPayload?.faces) &&
      meshPayload.faces.length > 0
  );
  const hasJoints = Boolean(Array.isArray(meshPayload?.joints) && meshPayload.joints.length > 0);
  const hasBall = Boolean(
    Array.isArray(meshPayload?.ball_positions) && meshPayload.ball_positions.some(isValidVec3)
  );

  const [displayMode, setDisplayMode] = useState("both");
  const [cameraMode, setCameraMode] = useState("fixed");
  const [fixedPreset, setFixedPreset] = useState("side");
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState(1);

  const minTime = hasDynamicData ? timestamps[0] : 0;
  const maxTime = hasDynamicData ? timestamps[timestamps.length - 1] : 0;
  const duration = Math.max(maxTime - minTime, 0.001);

  const [internalTime, setInternalTime] = useState(minTime);
  const timeRef = useRef(minTime);
  const lastEmittedRef = useRef(minTime);

  useEffect(() => {
    if (!hasDynamicData) return;
    if (hasMesh && hasJoints) {
      setDisplayMode("both");
    } else if (hasMesh) {
      setDisplayMode("mesh");
    } else {
      setDisplayMode("skeleton");
    }
    timeRef.current = minTime;
    lastEmittedRef.current = minTime;
    setInternalTime(minTime);
    setPlaying(true);
  }, [hasDynamicData, hasMesh, hasJoints, minTime, meshPayload]);

  useEffect(() => {
    if (!hasDynamicData) return;
    if (typeof currentTime !== "number" || !Number.isFinite(currentTime)) return;
    if (Math.abs(currentTime - lastEmittedRef.current) <= 1e-4) return;
    const clamped = Math.min(Math.max(currentTime, minTime), maxTime);
    timeRef.current = clamped;
    lastEmittedRef.current = clamped;
    setInternalTime(clamped);
  }, [currentTime, hasDynamicData, minTime, maxTime]);

  useEffect(() => {
    if (!hasDynamicData || !playing || cameraMode === "freeze_rotate") return undefined;
    let rafId = null;
    let prevTs = null;

    const tick = (now) => {
      if (prevTs != null) {
        const dt = Math.min((now - prevTs) / 1000, 0.1);
        let next = timeRef.current + dt * speed;
        if (next > maxTime) {
          next = minTime;
        }
        timeRef.current = next;
        lastEmittedRef.current = next;
        setInternalTime(next);
        if (onTimeChange) onTimeChange(next);
      }
      prevTs = now;
      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);
    return () => {
      if (rafId != null) window.cancelAnimationFrame(rafId);
    };
  }, [hasDynamicData, playing, cameraMode, speed, minTime, maxTime, onTimeChange]);

  const bonePairs = useMemo(
    () => resolveBonePairs(meshPayload?.joint_names),
    [meshPayload?.joint_names]
  );

  const sceneTransform = useMemo(() => computeSceneTransform(meshPayload), [meshPayload]);

  if (!hasDynamicData) {
    return (
      <div className="mesh-pane">
        <h2>3D Mesh</h2>
        <div className="media-frame">
          <MeshBoundary fallbackUrl={fallbackMeshUrl}>
            <Canvas camera={FALLBACK_CAMERA}>
              <color attach="background" args={["#111111"]} />
              <ambientLight intensity={0.7} />
              <directionalLight position={[2, 3, 4]} intensity={1.2} />
              <Suspense fallback={null}>
                <FallbackMesh url={fallbackMeshUrl} />
              </Suspense>
              <OrbitControls enablePan={false} enableZoom={false} />
            </Canvas>
          </MeshBoundary>
        </div>
        <p className="mesh-note">Demo reference mesh. Drag to rotate.</p>
      </div>
    );
  }

  const frameIndex = findNearestFrameIndex(timestamps, internalTime);
  const phases = Array.isArray(meshPayload.phases) ? meshPayload.phases : [];
  const activePhase = phases.find(
    (phase) => internalTime >= phase.start_s && internalTime <= phase.end_s
  );
  const reprojectionErrors = Array.isArray(meshPayload.reprojection_errors_px)
    ? meshPayload.reprojection_errors_px
    : null;
  const frameError =
    reprojectionErrors && Number.isFinite(reprojectionErrors[frameIndex])
      ? reprojectionErrors[frameIndex]
      : null;

  function handleCameraModeChange(nextMode) {
    setCameraMode(nextMode);
    if (nextMode === "freeze_rotate") {
      setPlaying(false);
    }
  }

  function handlePlayPause() {
    if (cameraMode === "freeze_rotate") {
      setCameraMode("fixed");
      setPlaying(true);
      return;
    }
    setPlaying((prev) => !prev);
  }

  function handleSeek(nextTime) {
    const clamped = Math.min(Math.max(nextTime, minTime), maxTime);
    timeRef.current = clamped;
    lastEmittedRef.current = clamped;
    setInternalTime(clamped);
    if (onTimeChange) onTimeChange(clamped);
  }

  const showMesh = hasMesh && (displayMode === "mesh" || displayMode === "both");
  const showSkeleton = hasJoints && (displayMode === "skeleton" || displayMode === "both");

  return (
    <div className="mesh-pane mesh-pane-interactive">
      <div className="replay-header">
        <h2>3D Shot Replay</h2>
        <div className="replay-badges">
          {activePhase ? (
            <span
              className="phase-pill"
              style={{
                backgroundColor: PHASE_META[activePhase.phase]?.color || "#334155",
              }}
            >
              {PHASE_META[activePhase.phase]?.label || activePhase.phase}
            </span>
          ) : null}
          {frameError != null ? (
            <span className="replay-meta-pill">Reproj {frameError.toFixed(1)} px</span>
          ) : null}
        </div>
      </div>

      <div className="replay-toolbar">
        <div className="toolbar-group" role="group" aria-label="Display mode">
          {[
            { id: "both", label: "Both", disabled: !hasMesh || !hasJoints },
            { id: "mesh", label: "Mesh", disabled: !hasMesh },
            { id: "skeleton", label: "Skeleton", disabled: !hasJoints },
          ].map((option) => (
            <button
              key={option.id}
              type="button"
              className={`chip-btn ${displayMode === option.id ? "active" : ""}`}
              disabled={option.disabled}
              onClick={() => setDisplayMode(option.id)}
            >
              {option.label}
            </button>
          ))}
        </div>

        <div className="toolbar-group" role="group" aria-label="Camera mode">
          {CAMERA_MODES.map((mode) => (
            <button
              key={mode.id}
              type="button"
              className={`chip-btn ${cameraMode === mode.id ? "active" : ""}`}
              onClick={() => handleCameraModeChange(mode.id)}
            >
              {mode.label}
            </button>
          ))}
        </div>

        {cameraMode === "fixed" ? (
          <div className="toolbar-group" role="group" aria-label="Fixed camera angle">
            {Object.entries(FIXED_CAMERA_PRESETS).map(([key, preset]) => (
              <button
                key={key}
                type="button"
                className={`chip-btn ${fixedPreset === key ? "active" : ""}`}
                onClick={() => setFixedPreset(key)}
              >
                {preset.label}
              </button>
            ))}
          </div>
        ) : null}
      </div>

      <div className="media-frame">
        <MeshBoundary fallbackUrl={fallbackMeshUrl}>
          <Canvas camera={{ position: FIXED_CAMERA_PRESETS.side.position, fov: 42 }}>
            <color attach="background" args={["#111111"]} />
            <ambientLight intensity={0.75} />
            <directionalLight position={[2.5, 4, 3.5]} intensity={1.25} />
            <directionalLight position={[-2.5, 1.5, -2]} intensity={0.45} />
            <gridHelper args={[4, 8, "#334155", "#1e293b"]} position={[0, -0.95, 0]} />
            <CameraRig cameraMode={cameraMode} fixedPreset={fixedPreset} />
            <group scale={[sceneTransform.scale, sceneTransform.scale, sceneTransform.scale]}>
              <group position={sceneTransform.center}>
                {showMesh ? (
                  <AnimatedHumanMesh
                    vertices={meshPayload.vertices}
                    faces={meshPayload.faces}
                    frameIndex={frameIndex}
                  />
                ) : null}
                {showSkeleton ? (
                  <AnimatedSkeleton
                    joints={meshPayload.joints}
                    jointNames={meshPayload.joint_names}
                    bonePairs={bonePairs}
                    frameIndex={frameIndex}
                  />
                ) : null}
                {hasBall ? (
                  <BallOverlay
                    ballPositions={meshPayload.ball_positions}
                    ballReleaseIndex={meshPayload.ball_release_index}
                    frameIndex={frameIndex}
                  />
                ) : null}
              </group>
            </group>
          </Canvas>
        </MeshBoundary>
      </div>

      <div className="replay-controls">
        <div className="playback-row">
          <button type="button" className="chip-btn active" onClick={handlePlayPause}>
            {playing && cameraMode !== "freeze_rotate" ? "Pause" : "Play"}
          </button>
          <span className="time-readout">
            {(internalTime - minTime).toFixed(2)}s / {duration.toFixed(2)}s
          </span>
          <div className="toolbar-group" role="group" aria-label="Playback speed">
            {PLAYBACK_SPEEDS.map((rate) => (
              <button
                key={rate}
                type="button"
                className={`chip-btn ${speed === rate ? "active" : ""}`}
                onClick={() => setSpeed(rate)}
              >
                {rate}x
              </button>
            ))}
          </div>
        </div>

        {phases.length > 0 ? (
          <div className="phase-track" aria-label="Shot phases">
            {phases.map((phase, idx) => {
              if (!Number.isFinite(phase?.start_s) || !Number.isFinite(phase?.end_s)) return null;
              const leftPct = Math.max(0, Math.min(100, ((phase.start_s - minTime) / duration) * 100));
              const widthPct = Math.max(
                2,
                Math.min(100 - leftPct, ((phase.end_s - phase.start_s) / duration) * 100)
              );
              const meta = PHASE_META[phase.phase] || { label: phase.phase, color: "#64748b" };
              return (
                <button
                  key={`${phase.phase}-${idx}`}
                  type="button"
                  className="phase-segment"
                  title={`${meta.label} (${phase.start_s.toFixed(2)}s – ${phase.end_s.toFixed(2)}s)`}
                  style={{
                    left: `${leftPct}%`,
                    width: `${widthPct}%`,
                    backgroundColor: meta.color,
                  }}
                  onClick={() => handleSeek(phase.start_s)}
                >
                  <span className="sr-only">{meta.label}</span>
                </button>
              );
            })}
          </div>
        ) : null}

        <input
          className="timeline-scrubber"
          type="range"
          min={minTime}
          max={maxTime > minTime ? maxTime : minTime + 0.001}
          step={0.005}
          disabled={maxTime <= minTime}
          value={internalTime}
          aria-label="Replay timeline"
          onChange={(event) => handleSeek(Number(event.target.value))}
        />

        {phases.length > 0 ? (
          <div className="phase-legend">
            {Object.entries(PHASE_META).map(([key, meta]) => {
              const matchingPhase = phases.find((p) => p.phase === key);
              if (!matchingPhase) return null;
              return (
                <button
                  key={key}
                  type="button"
                  className="legend-item"
                  onClick={() => handleSeek(matchingPhase.start_s)}
                >
                  <span className="legend-swatch" style={{ backgroundColor: meta.color }} />
                  <span>{meta.label}</span>
                </button>
              );
            })}
          </div>
        ) : null}
      </div>

      {Array.isArray(meshPayload.quality_flags) && meshPayload.quality_flags.length > 0 ? (
        <p className="mesh-note">
          Quality notes: {meshPayload.quality_flags.join(", ")}
        </p>
      ) : (
        <p className="mesh-note">
          {cameraMode === "freeze_rotate"
            ? "Paused. Drag to rotate, scroll to zoom."
            : "Switch to Freeze & Rotate to inspect any frame."}
        </p>
      )}
    </div>
  );
}

export default MeshReplayViewer;
