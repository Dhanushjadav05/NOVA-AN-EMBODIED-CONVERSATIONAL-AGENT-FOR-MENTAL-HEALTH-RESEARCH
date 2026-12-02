import React, { useState, useRef, useEffect } from "react";
import { RetroWindow } from "./RetroWindow";
import type { SessionSummary } from "../../api";
import { wsManager } from "../../api";

interface LiveSessionWindowProps {
  session: SessionSummary | null;
  activeQuestionText?: string;
  transcriptHistory?: Array<{ sender: "NOVA" | "You"; text: string; time: string; isAudio?: boolean }>;
  onSendMessage?: (text: string) => void;
  onSendAudio?: (audioBlob: Blob, audioBase64: string) => Promise<void>;
  onEndSession?: () => void;
  onSessionCreatedFromUnity?: (sessionId: string) => void;
  durationSeconds?: number;
  submitting?: boolean;
}

export const LiveSessionWindow: React.FC<LiveSessionWindowProps> = ({
  session,
  activeQuestionText = "How have you been feeling overall this week? You can take your time to share.",
  transcriptHistory = [],
  onEndSession,
  durationSeconds = 0,
  submitting = false,
}) => {
  // Live camera stream state
  const [latestFrameUrl, setLatestFrameUrl] = useState<string | null>(null);
  const [cameraActive, setCameraActive] = useState<boolean>(false);
  const [cameraStatusText, setCameraStatusText] = useState<string>("Awaiting participant camera feed");
  const [lastFrameTimestamp, setLastFrameTimestamp] = useState<number | null>(null);

  // Biometric telemetry state
  const [keypoints, setKeypoints] = useState<Array<[number, number]>>([]);
  const [gazeDirection, setGazeDirection] = useState<{ x: number; y: number; z: number } | null>(null);
  const [headPose, setHeadPose] = useState<{ rx: number; ry: number; rz: number } | null>(null);
  const [actionUnits, setActionUnits] = useState<Record<string, number>>({});
  const [trackingConfidence, setTrackingConfidence] = useState<number>(0);
  const [faceDetected, setFaceDetected] = useState<boolean>(false);

  // Overlay visualization toggles
  const [showMesh, setShowMesh] = useState<boolean>(true);
  const [showGaze, setShowGaze] = useState<boolean>(true);
  const [showHud, setShowHud] = useState<boolean>(true);

  const broadcastChannelRef = useRef<BroadcastChannel | null>(null);

  const formatTimer = (seconds: number) => {
    const hrs = String(Math.floor(seconds / 3600)).padStart(2, "0");
    const mins = String(Math.floor((seconds % 3600) / 60)).padStart(2, "0");
    const secs = String(seconds % 60).padStart(2, "0");
    return `${hrs}:${mins}:${secs}`;
  };

  // 1. Cross-tab BroadcastChannel frame streaming & state synchronization
  useEffect(() => {
    if (!session?.id) {
      setLatestFrameUrl(null);
      setCameraActive(false);
      setKeypoints([]);
      return;
    }

    const channelName = `nova_camera_feed_${session.id}`;
    let bc: BroadcastChannel | null = null;
    let globalBc: BroadcastChannel | null = null;

    const handleFrameEvent = (event: MessageEvent) => {
      const data = event.data;
      if (!data) return;

      // Filter by session if provided on global channel
      if (data.sessionId && data.sessionId !== session.id) {
        return;
      }

      if (data.type === "frame" && data.dataUrl) {
        setLatestFrameUrl(data.dataUrl);
        setCameraActive(true);
        setLastFrameTimestamp(data.timestamp || Date.now());
        setCameraStatusText("Live Video Stream Active (Local Broadcast)");
      } else if (data.type === "camera_state") {
        if (data.active) {
          setCameraActive(true);
          setCameraStatusText("Live Video Stream Active");
        } else {
          setCameraActive(false);
          if (data.error) {
            setCameraStatusText(`Camera error: ${data.error}`);
          } else {
            setCameraStatusText("Participant stopped camera stream");
          }
        }
      }
    };

    try {
      bc = new BroadcastChannel(channelName);
      broadcastChannelRef.current = bc;
      bc.onmessage = handleFrameEvent;

      globalBc = new BroadcastChannel("nova_camera_feed_active");
      globalBc.onmessage = handleFrameEvent;
    } catch (e) {
      console.warn("[LiveSessionWindow] BroadcastChannel init error:", e);
    }

    // 2. Fetch latest stored camera frame from backend API immediately
    const fetchLatestFrame = () => {
      fetch(`http://localhost:8000/session/${session.id}/camera/latest`)
        .then((res) => res.json())
        .then((data) => {
          if (data && data.has_frame && data.frame_image) {
            setLatestFrameUrl(data.frame_image);
            setCameraActive(true);
            setCameraStatusText("Live Video Stream Connected");
            if (data.signal_point) {
              applySignalPoint(data.signal_point);
            }
          }
        })
        .catch(() => {});
    };

    fetchLatestFrame();

    // Periodic background sync from backend (1.5s interval) as reliable fallback
    const pollTimer = setInterval(fetchLatestFrame, 1500);

    // 3. Subscribe to WebSocket camera features and turn events
    wsManager.connect(session.id);
    const cleanupWs = wsManager.subscribe((msg: any) => {
      if (msg.type === "camera_features") {
        if (msg.frame_image) {
          setLatestFrameUrl(msg.frame_image);
          setCameraActive(true);
          setCameraStatusText("Live Video Stream Active (Backend WS Sync)");
          setLastFrameTimestamp(Date.now());
        }
        if (msg.signal_point) {
          applySignalPoint(msg.signal_point);
        } else if (msg.metrics) {
          applyMetrics(msg.metrics);
        }
      }
    });

    return () => {
      clearInterval(pollTimer);
      if (bc) {
        bc.close();
      }
      if (globalBc) {
        globalBc.close();
      }
      cleanupWs();
    };
  }, [session?.id]);

  const applySignalPoint = (sp: any) => {
    if (sp.keypoints_2d && Array.isArray(sp.keypoints_2d)) {
      setKeypoints(sp.keypoints_2d);
    }
    if (sp.gaze_direction) {
      setGazeDirection(sp.gaze_direction);
    }
    if (sp.head_pose) {
      setHeadPose(sp.head_pose);
    }
    if (sp.aus) {
      setActionUnits(sp.aus);
    }
    if (sp.confidence !== undefined) {
      setTrackingConfidence(sp.confidence);
    }
    setFaceDetected(sp.success === 1 || sp.face_status === "available");
  };

  const applyMetrics = (metrics: any) => {
    if (metrics.keypoints_2d && Array.isArray(metrics.keypoints_2d)) {
      setKeypoints(metrics.keypoints_2d);
    }
    if (metrics.Rx !== undefined) {
      setHeadPose({ rx: metrics.Rx, ry: metrics.Ry, rz: metrics.Rz });
    }
    if (metrics.x_0 !== undefined) {
      setGazeDirection({
        x: (metrics.x_0 + metrics.x_1) / 2,
        y: (metrics.y_0 + metrics.y_1) / 2,
        z: -1,
      });
    }
    const aus: Record<string, number> = {};
    Object.keys(metrics).forEach((k) => {
      if (k.startsWith("AU")) aus[k] = metrics[k];
    });
    setActionUnits(aus);
    setFaceDetected(metrics.success === 1);
    setTrackingConfidence(metrics.confidence || 0);
  };

  // Compute Gaze Vector visualization coordinates
  const leftEyeCenter = { x: 260, y: 195 };
  const rightEyeCenter = { x: 380, y: 195 };
  const gazeDx = (gazeDirection?.x || 0) * 80;
  const gazeDy = -(gazeDirection?.y || 0) * 80;

  return (
    <RetroWindow
      title="Live Participant Surveillance & Real-Time Biometric Monitor"
      icon={<span className="text-sm">&#127916;</span>}
      className="h-full"
    >
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-2 flex-1">
        {/* Left Column: Live Participant Camera Feed & Biometric Overlays (7 cols) */}
        <div className="lg:col-span-7 flex flex-col gap-1.5">
          {/* Surveillance Viewport Container */}
          <div className="retro-inset relative bg-[#091513] aspect-[16/10] overflow-hidden flex flex-col justify-between p-2 border border-[#00FF66]/30">
            {/* Top Surveillance Status Badges */}
            <div className="flex items-center justify-between z-20 select-none">
              <div className="flex items-center gap-1.5 bg-black/85 px-2 py-0.5 rounded-[2px] font-mono text-[10px] text-[#00FF66] border border-[#00FF66]/40">
                <span className="w-2 h-2 rounded-full bg-emerald-500 animate-ping inline-block" />
                <span>{formatTimer(durationSeconds)}</span>
                <span className="text-white/40">|</span>
                <span className="text-white/80">640x480 RAW</span>
              </div>

              <div className="flex items-center gap-1.5 bg-black/85 px-2 py-0.5 rounded-[2px] text-[10px] border border-white/20 font-mono">
                <span
                  className={`w-2 h-2 rounded-full ${
                    cameraActive
                      ? faceDetected
                        ? "bg-emerald-400"
                        : "bg-teal-400 animate-pulse"
                      : "bg-amber-400"
                  }`}
                />
                <span className="text-white font-bold">
                  {cameraActive
                    ? faceDetected
                      ? `TRACKING LOCK (${(trackingConfidence * 100).toFixed(0)}%)`
                      : "FRAME ACTIVE (SEARCHING FACE)"
                    : "AWAITING PARTICIPANT STREAM"}
                </span>
              </div>
            </div>

            {/* Video Feed or Standby Radar */}
            {latestFrameUrl ? (
              <div className="absolute inset-0 w-full h-full flex items-center justify-center bg-black overflow-hidden z-0">
                {/* 1. Actual Participant Camera Image */}
                <img
                  src={latestFrameUrl}
                  alt="Live Participant Surveillance"
                  className="w-full h-full object-cover transform -scale-x-100"
                />

                {/* 2. Synchronized Real MediaPipe Biometric SVG Overlay */}
                <svg
                  className="absolute inset-0 w-full h-full pointer-events-none transform -scale-x-100"
                  viewBox="0 0 640 480"
                  preserveAspectRatio="xMidYMid slice"
                >
                  {/* Real MediaPipe 2D Facial Keypoints */}
                  {showMesh &&
                    keypoints.map((pt, i) => (
                      <circle
                        key={i}
                        cx={pt[0] * 640}
                        cy={pt[1] * 480}
                        r={i === 1 || i === 468 || i === 473 ? "2.5" : "1.2"}
                        fill={i === 468 || i === 473 ? "#00FFFF" : "#00FF66"}
                        opacity={i === 468 || i === 473 ? 0.9 : 0.6}
                      />
                    ))}

                  {/* Real Gaze Direction Vectors */}
                  {showGaze && gazeDirection && (
                    <>
                      {/* Left Eye Gaze Vector */}
                      <line
                        x1={leftEyeCenter.x}
                        y1={leftEyeCenter.y}
                        x2={leftEyeCenter.x + gazeDx}
                        y2={leftEyeCenter.y + gazeDy}
                        stroke="#00FFFF"
                        strokeWidth="2.5"
                        strokeLinecap="round"
                      />
                      <circle cx={leftEyeCenter.x} cy={leftEyeCenter.y} r="4" fill="#00FFFF" opacity="0.8" />
                      <circle
                        cx={leftEyeCenter.x + gazeDx}
                        cy={leftEyeCenter.y + gazeDy}
                        r="3"
                        fill="#00FF66"
                        className="animate-ping"
                      />

                      {/* Right Eye Gaze Vector */}
                      <line
                        x1={rightEyeCenter.x}
                        y1={rightEyeCenter.y}
                        x2={rightEyeCenter.x + gazeDx}
                        y2={rightEyeCenter.y + gazeDy}
                        stroke="#00FFFF"
                        strokeWidth="2.5"
                        strokeLinecap="round"
                      />
                      <circle cx={rightEyeCenter.x} cy={rightEyeCenter.y} r="4" fill="#00FFFF" opacity="0.8" />
                      <circle
                        cx={rightEyeCenter.x + gazeDx}
                        cy={rightEyeCenter.y + gazeDy}
                        r="3"
                        fill="#00FF66"
                        className="animate-ping"
                      />
                    </>
                  )}
                </svg>

                {/* 3. Real-Time Telemetry HUD Overlay */}
                {showHud && (
                  <div className="absolute bottom-2 left-2 z-10 bg-black/85 border border-[#00FF66]/40 p-1.5 rounded text-[9px] font-mono text-[#00FF66] select-none text-left space-y-0.5 backdrop-blur-sm">
                    <div className="font-bold text-white border-b border-white/20 pb-0.5 flex justify-between gap-3">
                      <span>BIOMETRIC TELEMETRY HUD</span>
                      <span>{lastFrameTimestamp ? `${Math.round((Date.now() - lastFrameTimestamp) / 1000)}s ago` : "LIVE"}</span>
                    </div>
                    <div>
                      HEAD POSE:{" "}
                      <span className="text-white">
                        Rx:{headPose ? headPose.rx.toFixed(1) : "0.0"}° Ry:{headPose ? headPose.ry.toFixed(1) : "0.0"}° Rz:{headPose ? headPose.rz.toFixed(1) : "0.0"}°
                      </span>
                    </div>
                    <div>
                      GAZE VECTOR:{" "}
                      <span className="text-cyan-300">
                        [{gazeDirection ? gazeDirection.x.toFixed(2) : "0.00"},{" "}
                        {gazeDirection ? gazeDirection.y.toFixed(2) : "0.00"},{" "}
                        {gazeDirection ? gazeDirection.z.toFixed(2) : "-1.00"}]
                      </span>
                    </div>
                    <div>
                      LANDMARKS: <span className="text-emerald-300">{keypoints.length > 0 ? `${keypoints.length} pts (MediaPipe)` : "Face Mesh Lock"}</span>
                    </div>
                  </div>
                )}
              </div>
            ) : (
              /* Honest Standby State when camera is inactive */
              <div className="absolute inset-0 w-full h-full flex flex-col items-center justify-center p-6 text-center z-0 bg-[#071311]">
                <div className="w-16 h-16 rounded-full border-2 border-dashed border-[#00FF66]/50 flex items-center justify-center mb-3 animate-spin duration-1000">
                  <span className="text-2xl text-[#00FF66]">&#128249;</span>
                </div>
                <h4 className="font-mono font-bold text-sm text-[#00FF66] tracking-wide mb-1">
                  AWAITING PARTICIPANT CAMERA FEED
                </h4>
                <p className="text-[11px] text-[#A6C4BC] max-w-md leading-relaxed font-sans mb-3">
                  The participant's webcam is captured securely within their dedicated portal window. Once the participant clicks{" "}
                  <strong className="text-white">Enable Camera</strong> in their portal tab, the real-time video stream and MediaPipe biometric mesh will appear here automatically.
                </p>
                <div className="flex items-center gap-2">
                  <span className="text-[10px] font-mono text-amber-300 bg-amber-950/60 border border-amber-800/60 px-2.5 py-1 rounded">
                    Status: {cameraStatusText}
                  </span>
                  {session && (
                    <button
                      type="button"
                      onClick={() => {
                        const portalUrl = `${window.location.origin}/participant-session/${session?.id || "P_0001"}`;
                        window.open(portalUrl, "_blank");
                      }}
                      className="retro-button px-2.5 py-1 font-bold text-[10px] bg-[#073E3B] text-white"
                    >
                      &#128065; Open Participant Portal
                    </button>
                  )}
                </div>
              </div>
            )}

            {/* Bottom Question Subtitle Prompt */}
            <div className="retro-window p-2 bg-[#FFFDF6] z-10 border border-[#453E32] text-left shadow-lg mt-auto">
              <div className="text-[10px] font-bold text-[#073E3B] uppercase tracking-wider mb-0.5 flex items-center justify-between">
                <span>Active NOVA Spoken Prompt</span>
                <span className="text-[9px] text-[#686253] font-mono">PPO Adaptive Dialogue</span>
              </div>
              <p className="text-[11px] text-[#211F1A] leading-snug font-medium">
                "{activeQuestionText}"
              </p>
            </div>
          </div>

          {/* Surveillance Controls Bar */}
          <div className="flex flex-wrap items-center justify-between gap-2 px-1">
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => setShowMesh(!showMesh)}
                className={`retro-button px-2 py-0.5 text-[10px] font-bold ${
                  showMesh ? "bg-[#DCEEE8] text-[#073E3B] border-[#073E3B]" : "text-[#686253]"
                }`}
                title="Toggle MediaPipe facial landmark mesh overlay"
              >
                Mesh: {showMesh ? "ON" : "OFF"}
              </button>
              <button
                type="button"
                onClick={() => setShowGaze(!showGaze)}
                className={`retro-button px-2 py-0.5 text-[10px] font-bold ${
                  showGaze ? "bg-[#DCEEE8] text-[#073E3B] border-[#073E3B]" : "text-[#686253]"
                }`}
                title="Toggle 3D eye gaze direction vector overlay"
              >
                Gaze: {showGaze ? "ON" : "OFF"}
              </button>
              <button
                type="button"
                onClick={() => setShowHud(!showHud)}
                className={`retro-button px-2 py-0.5 text-[10px] font-bold ${
                  showHud ? "bg-[#DCEEE8] text-[#073E3B] border-[#073E3B]" : "text-[#686253]"
                }`}
                title="Toggle biometric telemetry HUD overlay"
              >
                HUD: {showHud ? "ON" : "OFF"}
              </button>
            </div>

            <div className="flex items-center gap-1.5">
              {session && (
                <button
                  type="button"
                  onClick={() => {
                    const portalUrl = `${window.location.origin}/participant-session/${session?.id || "P_0001"}`;
                    window.open(portalUrl, "_blank");
                  }}
                  className="retro-button px-2.5 py-1 font-bold text-[11px] bg-[#073E3B] text-white hover:bg-[#0B534E]"
                  title="Open participant-facing Unity avatar portal in a separate tab or window"
                >
                  &#128065; Participant Portal (New Tab)
                </button>
              )}
              <button
                type="button"
                onClick={onEndSession}
                disabled={submitting}
                className="retro-button px-3 py-1 font-bold text-[11px] text-[#C94A4A] hover:bg-red-50 disabled:opacity-50"
              >
                End Session
              </button>
            </div>
          </div>
        </div>

        {/* Right Column: Conversational Turn Log & Action Unit Telemetry (5 cols) */}
        <div className="lg:col-span-5 flex flex-col gap-1.5">
          {/* Conversational Turn Log */}
          <div className="retro-window flex-1 flex flex-col overflow-hidden bg-[#E8DFCB] p-1">
            {/* Sub-header */}
            <div className="px-1.5 py-0.5 bg-[#073E3B] text-white text-[10px] font-bold flex items-center justify-between mb-1">
              <span>&#128172; Conversational Turn Log</span>
              <span className="font-mono text-[9px] text-teal-200">
                {session ? `ID: ${session.id.replace("session_", "")}` : "Live Transcript"}
              </span>
            </div>

            {/* Chat Messages Well */}
            <div className="retro-inset flex-1 p-2 bg-[#FFFDF6] overflow-y-auto space-y-2 text-left max-h-[220px]">
              {transcriptHistory.length === 0 ? (
                <div className="p-4 text-center text-[#686253] text-[11px] italic">
                  Awaiting first conversational turn from participant...
                </div>
              ) : (
                transcriptHistory.map((item, idx) => {
                  const isNova = item.sender === "NOVA";
                  return (
                    <div
                      key={idx}
                      className={`p-1.5 text-[11px] border leading-tight ${
                        isNova
                          ? "bg-[#FFFDF6] border-[#D4CBBA] text-[#211F1A]"
                          : "bg-[#E6F0FA] border-[#A8C7E8] text-[#1D3B5C] ml-3"
                      }`}
                    >
                      <div className="flex items-center justify-between mb-0.5">
                        <div className="flex items-center gap-1.5">
                          <span
                            className={`text-[10px] font-bold uppercase ${
                              isNova ? "text-[#073E3B]" : "text-[#2B6094]"
                            }`}
                          >
                            {item.sender}
                          </span>
                          {!isNova && (
                            <span className="text-[8px] bg-emerald-100 text-emerald-800 px-1 rounded-[1px] font-mono">
                              Whisper ASR
                            </span>
                          )}
                        </div>
                        <span className="text-[9px] text-[#8C8472] font-mono">{item.time}</span>
                      </div>
                      <p className="text-[#211F1A]">{item.text}</p>
                    </div>
                  );
                })
              )}
            </div>

            {/* Live Facial Action Unit Telemetry Strip */}
            <div className="mt-1 p-1 bg-[#E8DFCB] border-t border-[#8C8472]/40 text-left">
              <div className="text-[10px] font-bold text-[#073E3B] mb-1 flex items-center justify-between font-mono">
                <span>LIVE FACS ACTION UNITS (MEDIAPIPE)</span>
                <span className="text-[9px] text-[#686253]">
                  {Object.keys(actionUnits).length > 0 ? "STREAMING" : "STANDBY"}
                </span>
              </div>
              <div className="grid grid-cols-3 gap-1 font-mono text-[9px]">
                {Object.keys(actionUnits).length > 0 ? (
                  Object.entries(actionUnits)
                    .slice(0, 6)
                    .map(([au, val]) => (
                      <div key={au} className="retro-inset p-1 bg-[#FFFDF6] flex justify-between">
                        <span className="text-[#073E3B] font-bold">{au}:</span>
                        <span>{typeof val === "number" ? val.toFixed(2) : val}</span>
                      </div>
                    ))
                ) : (
                  <div className="col-span-3 text-center text-[#686253] py-1 text-[10px]">
                    Action unit outputs will populate once camera frames stream.
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>
      </div>
    </RetroWindow>
  );
};
