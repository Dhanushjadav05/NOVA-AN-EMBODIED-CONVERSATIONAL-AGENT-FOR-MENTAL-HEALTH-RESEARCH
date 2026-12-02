import React, { useState, useRef, useEffect, useCallback } from "react";
import { api, wsManager } from "../api";
import { audioRecorder } from "../utils/audioRecorder";
import { Mic, MicOff, Camera, CameraOff, LogOut, CheckCircle, AlertCircle, Loader2 } from "lucide-react";

interface ParticipantPortalProps {
  sessionId: string;
  onExit?: () => void;
}

export const ParticipantPortal: React.FC<ParticipantPortalProps> = ({ sessionId, onExit }) => {
  // Conversational state
  const [activeQuestion, setActiveQuestion] = useState<string>(
    "Hello! Welcome to your session. How have you been feeling overall lately?"
  );
  const [turnIndex, setTurnIndex] = useState<number>(1);
  const [lastUserTranscript, setLastUserTranscript] = useState<string | null>(null);
  const [interactionState, setInteractionState] = useState<
    "ready" | "recording" | "processing" | "responding" | "error"
  >("ready");
  const [statusMessage, setStatusMessage] = useState<string>("Ready to interact");

  // Camera state
  const [isCameraActive, setIsCameraActive] = useState<boolean>(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const frameUploadIntervalRef = useRef<any>(null);
  const localBroadcastIntervalRef = useRef<any>(null);
  const broadcastChannelRef = useRef<BroadcastChannel | null>(null);

  // Microphone state
  const [micLevel, setMicLevel] = useState<number>(0);
  const [recordingSeconds, setRecordingSeconds] = useState<number>(0);
  const [micError, setMicError] = useState<string | null>(null);
  const recordTimerRef = useRef<any>(null);
  const isRecordingRef = useRef<boolean>(false);
  const isSpacePressedRef = useRef<boolean>(false);
  const isProcessingRef = useRef<boolean>(false);

  // Unity state
  const unityIframeRef = useRef<HTMLIFrameElement | null>(null);
  const [unityOnline, setUnityOnline] = useState<boolean>(false);

  // Session completion modal
  const [sessionCompleted, setSessionCompleted] = useState<boolean>(false);

  const globalBroadcastRef = useRef<BroadcastChannel | null>(null);
  const audioPlayerRef = useRef<HTMLAudioElement | null>(null);
  const lastPlayedTurnRef = useRef<string | null>(null);
  const lipSyncTimerRef = useRef<any>(null);

  // Play synthesized avatar speech audio and dispatch turn to Unity for facial/lip sync
  const playAvatarSpeechAndSync = useCallback((turnData: any) => {
    if (!turnData) return;

    const turnKey = String(turnData.turn_id || turnData.turn_number || turnData.id || Date.now());
    if (lastPlayedTurnRef.current === turnKey) {
      console.log("[ParticipantPortal] Skipping duplicate turn audio playback:", turnKey);
      return;
    }
    lastPlayedTurnRef.current = turnKey;
    isProcessingRef.current = false;

    // 1. Extract next dialogue prompt text
    const nextQ =
      turnData.response?.text ||
      turnData.next_action?.text ||
      turnData.avatar_text ||
      turnData.messages?.[0]?.text;
    if (nextQ) {
      setActiveQuestion(nextQ);
      setTurnIndex((t) => t + 1);
    }

    // 2. Extract user transcript if provided
    const userText = turnData.user_transcript || turnData.transcript;
    if (userText) {
      setLastUserTranscript(userText);
    }

    // 3. Extract audio URL
    const rawAudioUrl =
      turnData.response?.audio_url ||
      turnData.messages?.[0]?.audio_url ||
      turnData.next_action?.audio_url ||
      turnData.avatar_audio_url;

    const fullAudioUrl = rawAudioUrl
      ? rawAudioUrl.startsWith("http")
        ? rawAudioUrl
        : `${window.location.origin}${rawAudioUrl.startsWith("/") ? "" : "/"}${rawAudioUrl}`
      : null;

    // 4. Dispatch to Unity iframe for avatar lip sync and expressions
    if (unityIframeRef.current?.contentWindow) {
      try {
        const unityPayload = {
          session_id: turnData.session_id || sessionId,
          turn_id: turnData.turn_id || `turn_${turnIndex}`,
          turn_number: turnData.turn_number || turnIndex,
          user_transcript: userText || "",
          audio_analysis: turnData.audio_analysis || {},
          messages: turnData.messages || [
            {
              text: nextQ || "",
              facial_expression: turnData.response?.facial_expression || "neutral",
              animation: turnData.response?.animation || "talking",
              audio_url: fullAudioUrl || rawAudioUrl || "",
              lip_sync_url: turnData.response?.lip_sync_url || "",
            },
          ],
          response: {
            text: nextQ || "",
            facial_expression: turnData.response?.facial_expression || "neutral",
            animation: turnData.response?.animation || "talking",
            audio_url: fullAudioUrl || rawAudioUrl || "",
            lip_sync_url: turnData.response?.lip_sync_url || "",
          },
          processing_time_seconds: turnData.processing_time_seconds || 1.0,
        };

        unityIframeRef.current.contentWindow.postMessage(
          {
            action: "play_turn",
            turnJson: JSON.stringify(unityPayload),
          },
          "*"
        );
      } catch (e) {
        console.warn("[ParticipantPortal] postMessage to Unity failed:", e);
      }
    }

    // 5. Play audio via HTML5 Audio element and drive live speech lip sync in Unity
    if (fullAudioUrl) {
      console.log("[ParticipantPortal] Playing avatar speech audio with lip sync:", fullAudioUrl);
      if (!audioPlayerRef.current) {
        audioPlayerRef.current = new Audio();
      }
      const player = audioPlayerRef.current;
      player.pause();
      player.src = fullAudioUrl;

      // Fetch lip-sync cues if available
      const rawLipSyncUrl =
        turnData.response?.lip_sync_url ||
        turnData.messages?.[0]?.lip_sync_url ||
        turnData.next_action?.lip_sync_url ||
        turnData.avatar_lip_sync_url;

      const fullLipSyncUrl = rawLipSyncUrl
        ? rawLipSyncUrl.startsWith("http")
          ? rawLipSyncUrl
          : `${window.location.origin}${rawLipSyncUrl.startsWith("/") ? "" : "/"}${rawLipSyncUrl}`
        : null;

      let mouthCues: Array<{ start: number; end: number; value: string }> = [];
      if (fullLipSyncUrl) {
        fetch(fullLipSyncUrl)
          .then((res) => (res.ok ? res.json() : null))
          .then((data) => {
            if (data?.mouthCues?.length) {
              mouthCues = data.mouthCues;
              console.log(`[ParticipantPortal] Loaded ${mouthCues.length} mouth cues for lip sync.`);
              if (unityIframeRef.current?.contentWindow) {
                unityIframeRef.current.contentWindow.postMessage(
                  { action: "load_lip_sync", lipSyncJson: JSON.stringify(data) },
                  "*"
                );
              }
            }
          })
          .catch((err) => console.warn("[ParticipantPortal] Failed to fetch lip-sync JSON:", err));
      }

      let analyserNode: AnalyserNode | null = null;
      let dataArray: Uint8Array | null = null;

      try {
        const AudioContextClass = window.AudioContext || (window as any).webkitAudioContext;
        if (AudioContextClass) {
          if (!(window as any)._novaAudioCtx) {
            (window as any)._novaAudioCtx = new AudioContextClass();
          }
          const audioContext: AudioContext = (window as any)._novaAudioCtx;
          if (audioContext.state === "suspended") {
            audioContext.resume();
          }
          if (!(player as any)._sourceConnected) {
            player.crossOrigin = "anonymous";
            const source = audioContext.createMediaElementSource(player);
            analyserNode = audioContext.createAnalyser();
            analyserNode.fftSize = 128;
            source.connect(analyserNode);
            analyserNode.connect(audioContext.destination);
            (player as any)._sourceConnected = true;
            (player as any)._analyserNode = analyserNode;
          } else {
            analyserNode = (player as any)._analyserNode;
          }
          if (analyserNode) {
            dataArray = new Uint8Array(analyserNode.frequencyBinCount);
          }
        }
      } catch (e) {
        console.warn("[ParticipantPortal] Web Audio analyser fallback active:", e);
      }

      const stopLipSync = () => {
        if (lipSyncTimerRef.current) {
          clearInterval(lipSyncTimerRef.current);
          lipSyncTimerRef.current = null;
        }
        if (unityIframeRef.current?.contentWindow) {
          unityIframeRef.current.contentWindow.postMessage({ action: "set_speaking", speaking: 0 }, "*");
          unityIframeRef.current.contentWindow.postMessage({ action: "set_mouth_amount", amount: 0 }, "*");
          unityIframeRef.current.contentWindow.postMessage({ action: "set_mouth_cue", cue: "X" }, "*");
          unityIframeRef.current.contentWindow.postMessage({ action: "reset_mouth" }, "*");
        }
      };

      const startLipSync = () => {
        stopLipSync();
        if (unityIframeRef.current?.contentWindow) {
          unityIframeRef.current.contentWindow.postMessage({ action: "set_speaking", speaking: 1 }, "*");
        }

        let tick = 0;
        // 35ms interval (~30fps) for smooth mouth & jaw articulation
        lipSyncTimerRef.current = setInterval(() => {
          if (!unityIframeRef.current?.contentWindow || !audioPlayerRef.current) return;
          if (audioPlayerRef.current.paused || audioPlayerRef.current.ended) {
            stopLipSync();
            return;
          }

          let mouthAmount = 0;
          if (analyserNode && dataArray) {
            try {
              (analyserNode as any).getByteFrequencyData(dataArray);
              let sum = 0;
              for (let i = 0; i < dataArray.length; i++) {
                sum += dataArray[i];
              }
              const avg = sum / dataArray.length;
              if (avg > 8) {
                mouthAmount = Math.min(1.0, (avg / 110));
              }
            } catch (err) {}
          }

          // Fallback to organic speech rhythm if analyser is unavailable or muted
          if (mouthAmount <= 0.05) {
            const t = tick * 0.35;
            const primarySyllable = Math.abs(Math.sin(t * 3.2));
            const harmonic = 0.5 + 0.5 * Math.sin(t * 1.3);
            mouthAmount = primarySyllable * harmonic * 0.85;
          }

          const cue = mouthAmount > 0.55 ? "D" : mouthAmount > 0.3 ? "C" : mouthAmount > 0.1 ? "B" : "X";

          unityIframeRef.current.contentWindow.postMessage(
            { action: "set_mouth_amount", amount: mouthAmount },
            "*"
          );
          unityIframeRef.current.contentWindow.postMessage(
            { action: "set_mouth_cue", cue },
            "*"
          );
          unityIframeRef.current.contentWindow.postMessage(
            { action: "speech_pulse", cue, amount: mouthAmount },
            "*"
          );
          tick++;
        }, 35);
      };

      player.onplay = () => {
        setInteractionState("responding");
        setStatusMessage("NOVA is speaking...");
        startLipSync();
      };
      player.onended = () => {
        setInteractionState("ready");
        setStatusMessage("Ready — Hold SPACEBAR or button to speak");
        stopLipSync();
      };
      player.onerror = (e) => {
        console.warn("[ParticipantPortal] HTML5 Audio playback error:", e);
        setInteractionState("ready");
        setStatusMessage("Ready — Hold SPACEBAR or button to speak");
        stopLipSync();
      };
      player.onpause = () => {
        stopLipSync();
      };

      player.play().catch((err) => {
        console.warn("[ParticipantPortal] HTML5 Audio play() error:", err);
        setInteractionState("ready");
        setStatusMessage("Ready — Hold SPACEBAR or button to speak");
        stopLipSync();
      });
    } else {
      setInteractionState("responding");
      setStatusMessage("NOVA is responding");
      setTimeout(() => {
        setInteractionState("ready");
        setStatusMessage("Ready — Hold SPACEBAR or button to speak");
      }, 4000);
    }
  }, [sessionId, turnIndex]);

  // Initialize BroadcastChannel for instant zero-latency cross-tab frame streaming
  useEffect(() => {
    if (!sessionId) return;
    try {
      broadcastChannelRef.current = new BroadcastChannel(`nova_camera_feed_${sessionId}`);
      globalBroadcastRef.current = new BroadcastChannel("nova_camera_feed_active");
    } catch (e) {
      console.warn("[ParticipantPortal] BroadcastChannel not supported in this browser:", e);
    }

    return () => {
      if (broadcastChannelRef.current) {
        broadcastChannelRef.current.close();
        broadcastChannelRef.current = null;
      }
      if (globalBroadcastRef.current) {
        globalBroadcastRef.current.close();
        globalBroadcastRef.current = null;
      }
      if (audioPlayerRef.current) {
        audioPlayerRef.current.pause();
        audioPlayerRef.current.src = "";
      }
    };
  }, [sessionId]);

  // Ensure video element receives stream whenever camera becomes active
  useEffect(() => {
    if (isCameraActive && mediaStreamRef.current && videoRef.current) {
      if (videoRef.current.srcObject !== mediaStreamRef.current) {
        videoRef.current.srcObject = mediaStreamRef.current;
      }
      videoRef.current.play().catch((e) => console.warn("[ParticipantPortal] Video play error:", e));
    }
  }, [isCameraActive]);

  // 1. Initialize Unity session synchronization
  useEffect(() => {
    (window as any).onNovaUnityEvent = (eventType: string, payload: string) => {
      console.log(`[ParticipantPortal] Unity event: ${eventType}`, payload);
      if (eventType === "avatar_ready") {
        setUnityOnline(true);
      }
    };

    (window as any).onNovaUnityReady = () => {
      setUnityOnline(true);
    };

    return () => {
      delete (window as any).onNovaUnityEvent;
      delete (window as any).onNovaUnityReady;
    };
  }, []);

  useEffect(() => {
    if (sessionId && unityIframeRef.current?.contentWindow) {
      try {
        unityIframeRef.current.contentWindow.postMessage(
          { action: "init_session", sessionId },
          "*"
        );
      } catch (e) {
        console.warn("[ParticipantPortal] postMessage init_session failed:", e);
      }
    }
  }, [sessionId, unityOnline]);

  // 2. Connect to WebSocket for real-time session events
  useEffect(() => {
    if (!sessionId) return;
    wsManager.connect(sessionId);
    const cleanupWs = wsManager.subscribe((msg: any) => {
      if (msg.type === "turn_completed" && msg.data) {
        playAvatarSpeechAndSync(msg.data);
      } else if (msg.type === "session_state_changed") {
        if (msg.state === "ended" || msg.state === "completed") {
          setSessionCompleted(true);
        }
      }
    });

    return () => {
      cleanupWs();
    };
  }, [sessionId, playAvatarSpeechAndSync]);

  // 3. Camera capture & cross-tab frame streaming
  const startCamera = async () => {
    setCameraError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480, frameRate: 15 },
        audio: false,
      });
      mediaStreamRef.current = stream;
      setIsCameraActive(true);

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        try {
          await videoRef.current.play();
        } catch (e) {
          console.warn("[ParticipantPortal] Video play error:", e);
        }
      }

      broadcastChannelRef.current?.postMessage({
        type: "camera_state",
        active: true,
        sessionId,
      });
      globalBroadcastRef.current?.postMessage({
        type: "camera_state",
        active: true,
        sessionId,
      });

      // Canvas for frame extraction
      const canvas = document.createElement("canvas");
      canvas.width = 640;
      canvas.height = 480;
      const ctx = canvas.getContext("2d");
      let frameCount = 0;

      // Local high-speed cross-tab broadcast (10 FPS) for smooth researcher surveillance
      localBroadcastIntervalRef.current = setInterval(() => {
        const video = videoRef.current;
        if (!video || !ctx) return;

        // Auto-reconnect srcObject if needed
        if (mediaStreamRef.current && video.srcObject !== mediaStreamRef.current) {
          video.srcObject = mediaStreamRef.current;
          video.play().catch(() => {});
        }

        if (video.readyState < 2) return;

        const w = video.videoWidth || 640;
        const h = video.videoHeight || 480;
        if (canvas.width !== w || canvas.height !== h) {
          canvas.width = w;
          canvas.height = h;
        }

        ctx.drawImage(video, 0, 0, w, h);
        try {
          const dataUrl = canvas.toDataURL("image/jpeg", 0.65);
          broadcastChannelRef.current?.postMessage({
            type: "frame",
            dataUrl,
            sessionId,
            timestamp: Date.now(),
          });
          globalBroadcastRef.current?.postMessage({
            type: "frame",
            dataUrl,
            sessionId,
            timestamp: Date.now(),
          });
        } catch (_) {}
      }, 100);

      // Backend MediaPipe ingestion stream (1.0s) for genuine AU & gaze feature computation
      frameUploadIntervalRef.current = setInterval(() => {
        const video = videoRef.current;
        if (!video || !ctx) return;
        if (video.readyState < 2) return;

        const w = video.videoWidth || 640;
        const h = video.videoHeight || 480;
        if (canvas.width !== w || canvas.height !== h) {
          canvas.width = w;
          canvas.height = h;
        }

        ctx.drawImage(video, 0, 0, w, h);
        canvas.toBlob(
          (blob) => {
            if (blob && sessionId) {
              frameCount++;
              const formData = new FormData();
              formData.append("file", blob, `frame_${frameCount}.jpg`);
              formData.append("timestamp_ms", String(Date.now()));
              formData.append("frame_index", String(frameCount));

              fetch(`http://localhost:8000/session/${sessionId}/camera/frame`, {
                method: "POST",
                body: formData,
              }).catch((e) => console.debug("[ParticipantPortal] Frame post debug:", e));
            }
          },
          "image/jpeg",
          0.8
        );
      }, 1000);
    } catch (err: any) {
      console.warn("[ParticipantPortal] Camera permission denied/failed:", err);
      const errMsg = err.message || "Camera access permission was denied.";
      setCameraError(errMsg);
      setIsCameraActive(false);
      broadcastChannelRef.current?.postMessage({
        type: "camera_state",
        active: false,
        error: errMsg,
      });
      globalBroadcastRef.current?.postMessage({
        type: "camera_state",
        active: false,
        error: errMsg,
      });
    }
  };

  const stopCamera = () => {
    if (localBroadcastIntervalRef.current) {
      clearInterval(localBroadcastIntervalRef.current);
      localBroadcastIntervalRef.current = null;
    }
    if (frameUploadIntervalRef.current) {
      clearInterval(frameUploadIntervalRef.current);
      frameUploadIntervalRef.current = null;
    }
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((track) => track.stop());
      mediaStreamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setIsCameraActive(false);
    broadcastChannelRef.current?.postMessage({
      type: "camera_state",
      active: false,
    });
  };

  useEffect(() => {
    return () => {
      stopCamera();
    };
  }, []);

  // 4. Speech capture using audioRecorder
  const handleStartSpeaking = useCallback(async () => {
    if (isProcessingRef.current || isRecordingRef.current) return;
    setMicError(null);
    setRecordingSeconds(0);
    isRecordingRef.current = true;
    setInteractionState("recording");
    setStatusMessage("Recording speech...");

    try {
      if (!audioPlayerRef.current) {
        audioPlayerRef.current = new Audio();
      }
      await audioRecorder.start((lvl) => {
        setMicLevel(lvl);
      });
      recordTimerRef.current = setInterval(() => {
        setRecordingSeconds((s) => s + 1);
      }, 1000);
    } catch (err: any) {
      console.error("[ParticipantPortal] Microphone start failed:", err);
      setMicError(err.message || "Failed to access microphone.");
      isRecordingRef.current = false;
      setInteractionState("error");
      setStatusMessage("Microphone error");
    }
  }, []);

  const handleStopSpeaking = useCallback(async () => {
    if (!isRecordingRef.current) return;
    if (recordTimerRef.current) {
      clearInterval(recordTimerRef.current);
      recordTimerRef.current = null;
    }
    isRecordingRef.current = false;
    isProcessingRef.current = true;
    setInteractionState("processing");
    setStatusMessage("Transcribing speech (Whisper ASR) & generating response...");

    try {
      const result = await audioRecorder.stop();
      // Submit genuine audio turn to backend
      const res = await api.submitTurnAudio(sessionId, result.blob, {
        turn_index: turnIndex,
      });

      if (res) {
        playAvatarSpeechAndSync(res);
      } else {
        setInteractionState("ready");
        setStatusMessage("Ready — Hold SPACEBAR or button to speak");
      }
    } catch (err: any) {
      console.error("[ParticipantPortal] Audio turn submission failed:", err);
      setMicError(err.message || "Turn processing error.");
      setInteractionState("error");
      setStatusMessage("Audio submission failed");
    } finally {
      isProcessingRef.current = false;
      setMicLevel(0);
      setRecordingSeconds(0);
    }
  }, [sessionId, turnIndex, playAvatarSpeechAndSync]);

  // 5. Spacebar Push-to-Talk Event Listeners
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.code === "Space" || e.key === " ") {
        // Prevent scrolling while using spacebar for push-to-talk
        e.preventDefault();

        // Avoid repeated keydown firing while holding down
        if (e.repeat || isSpacePressedRef.current) return;
        isSpacePressedRef.current = true;

        if (!isProcessingRef.current && !isRecordingRef.current) {
          handleStartSpeaking();
        }
      }
    };

    const handleKeyUp = (e: KeyboardEvent) => {
      if (e.code === "Space" || e.key === " ") {
        e.preventDefault();
        if (!isSpacePressedRef.current) return;
        isSpacePressedRef.current = false;

        if (isRecordingRef.current) {
          handleStopSpeaking();
        }
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    window.addEventListener("keyup", handleKeyUp);

    return () => {
      window.removeEventListener("keydown", handleKeyDown);
      window.removeEventListener("keyup", handleKeyUp);
    };
  }, [handleStartSpeaking, handleStopSpeaking]);

  // 6. Stop / Finish session
  const handleFinishSession = async () => {
    if (confirm("Are you sure you would like to conclude your research session?")) {
      stopCamera();
      try {
        await api.endSession(sessionId);
      } catch (_) {}
      setSessionCompleted(true);
    }
  };

  return (
    <div className="fixed inset-0 w-screen h-screen bg-[#071311] text-white flex flex-col font-sans select-none overflow-hidden z-50">
      {/* Top Participant Navigation Bar */}
      <header className="h-14 bg-[#0A1D1A] border-b border-[#173833] px-6 flex items-center justify-between z-20">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-full bg-[#00FF66]/10 border border-[#00FF66]/40 flex items-center justify-center font-bold font-mono text-[#00FF66] text-sm">
            N
          </div>
          <div>
            <h1 className="text-sm font-semibold tracking-wide text-white">NOVA Research Interaction</h1>
            <p className="text-[11px] text-teal-300/70 font-mono">Session ID: {sessionId}</p>
          </div>
        </div>

        {/* Status Indicators */}
        <div className="flex items-center gap-4 text-xs font-mono">
          <div className="flex items-center gap-2">
            <span
              className={`w-2.5 h-2.5 rounded-full ${
                unityOnline ? "bg-emerald-400 animate-pulse" : "bg-amber-400"
              }`}
            />
            <span className="text-slate-300">
              {unityOnline ? "Virtual Human Online" : "Initializing Human Model..."}
            </span>
          </div>

          <div className="flex items-center gap-2">
            <span
              className={`w-2.5 h-2.5 rounded-full ${
                isCameraActive ? "bg-teal-400" : "bg-slate-500"
              }`}
            />
            <span className="text-slate-300">{isCameraActive ? "Camera Active" : "Camera Idle"}</span>
          </div>

          <div className="bg-[#122A26] px-3 py-1 rounded text-[11px] text-teal-200 border border-[#1C443E]">
            Turn #{turnIndex}
          </div>

          <button
            onClick={handleFinishSession}
            className="flex items-center gap-1.5 px-3 py-1 bg-rose-950/80 hover:bg-rose-900 border border-rose-700/60 text-rose-200 rounded text-xs transition"
          >
            <LogOut className="w-3.5 h-3.5" /> End Session
          </button>
        </div>
      </header>

      {/* Main Interactive Stage */}
      <main className="flex-1 relative flex flex-col items-center justify-center overflow-hidden bg-black">
        {/* Large Unity WebGL Virtual Human */}
        <iframe
          ref={unityIframeRef}
          id="nova-unity-viewport"
          src="/unity/index.html"
          title="NOVA Virtual Avatar"
          className="absolute inset-0 w-full h-full border-0 z-0 bg-[#091513]"
          allow="camera; microphone; autoplay; fullscreen"
        />

        {/* Participant Live Camera Preview Box (Picture-in-Picture) */}
        <div className="absolute top-4 right-4 z-20 w-52 bg-[#091513]/90 border border-[#173833] rounded-lg shadow-2xl p-2 flex flex-col gap-2 backdrop-blur-md">
          <div className="flex items-center justify-between text-[11px] text-teal-200 font-mono pb-1 border-b border-[#173833]">
            <span className="flex items-center gap-1.5">
              <Camera className="w-3.5 h-3.5 text-teal-400" /> Participant Video
            </span>
            {isCameraActive && (
              <span className="w-2 h-2 rounded-full bg-emerald-500 animate-ping" />
            )}
          </div>

          <div className="relative aspect-[4/3] bg-black rounded overflow-hidden flex items-center justify-center border border-teal-950">
            {/* Always keep video mounted so videoRef is never null */}
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              onLoadedMetadata={() => {
                if (videoRef.current) {
                  videoRef.current.play().catch((e) => console.warn("[ParticipantPortal] Video play error:", e));
                }
              }}
              className={`w-full h-full object-cover transform -scale-x-100 ${
                isCameraActive ? "block" : "hidden"
              }`}
            />
            {!isCameraActive && (
              <div className="text-center p-3 text-[11px] text-slate-400 flex flex-col items-center gap-2">
                <CameraOff className="w-6 h-6 text-slate-500" />
                <span>Camera feed inactive. Grant permission to begin tracking.</span>
              </div>
            )}
          </div>

          {/* Camera Permission Controls */}
          <div className="flex items-center justify-between gap-1.5 pt-0.5">
            {!isCameraActive ? (
              <button
                onClick={startCamera}
                className="w-full py-1 px-2 bg-teal-800 hover:bg-teal-700 text-white rounded text-[11px] font-medium transition flex items-center justify-center gap-1.5"
              >
                <Camera className="w-3 h-3" /> Enable Camera
              </button>
            ) : (
              <button
                onClick={stopCamera}
                className="w-full py-1 px-2 bg-slate-800 hover:bg-slate-700 text-slate-300 rounded text-[11px] transition flex items-center justify-center gap-1.5"
              >
                <CameraOff className="w-3 h-3" /> Stop Camera
              </button>
            )}
          </div>

          {cameraError && (
            <p className="text-[10px] text-rose-400 leading-tight flex items-start gap-1">
              <AlertCircle className="w-3 h-3 shrink-0 mt-0.5" />
              <span>{cameraError}</span>
            </p>
          )}
        </div>

        {/* Compact Dialogue Subtitle Card — Positioned in top-left corner so it NEVER covers the avatar's face */}
        <div className="absolute top-3 left-3 z-20 w-[285px] min-h-[225px] bg-[#091816] border border-[#173833] rounded-xl p-3.5 shadow-2xl text-left flex flex-col justify-between">
          <div className="flex items-center justify-between gap-2 border-b border-[#173833]/80 pb-1.5">
            <span className="text-[10px] uppercase font-bold tracking-wider text-teal-400 font-mono">
              NOVA Virtual Human
            </span>
            {interactionState === "processing" && (
              <span className="flex items-center gap-1 text-[10px] text-amber-300 font-mono">
                <Loader2 className="w-3 h-3 animate-spin" /> {statusMessage}
              </span>
            )}
            {interactionState === "responding" && (
              <span className="flex items-center gap-1 text-[10px] text-emerald-300 font-mono">
                &#9654; Speaking
              </span>
            )}
            {interactionState === "ready" && (
              <span className="text-[10px] text-teal-300/70 font-mono">Ready</span>
            )}
          </div>

          <p className="text-xs text-white leading-relaxed font-medium line-clamp-4">
            "{activeQuestion}"
          </p>

          {/* Read-only recognized transcript of participant's prior turn */}
          {lastUserTranscript ? (
            <div className="text-[10px] text-teal-200/90 font-mono bg-[#06110F]/80 border border-teal-900/60 rounded px-2 py-1 truncate">
              <span className="text-teal-400 font-bold uppercase mr-1">You:</span>
              "{lastUserTranscript}"
            </div>
          ) : (
            <div className="text-[10px] text-slate-400 font-mono">
              Status: Ready for your spoken response
            </div>
          )}
        </div>

        {/* Bottom Right Protocol & Study Info Badge (Cleverly masks bottom-right legacy Unity GUI) */}
        <div className="absolute bottom-4 right-4 z-20 w-[470px] min-h-[255px] bg-[#091816] border border-[#173833] rounded-xl p-4 shadow-2xl text-left pointer-events-auto flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between text-[11px] font-mono text-teal-300 pb-2 border-b border-[#173833]">
              <span className="font-bold tracking-wider uppercase">Active Research Protocol</span>
              <span className="text-[10px] text-emerald-400 font-bold bg-[#122A26] px-2 py-0.5 rounded border border-[#1C443E]">
                TURN #{turnIndex}
              </span>
            </div>
            <div className="text-xs text-slate-300 mt-2.5 space-y-1.5 font-sans">
              <div className="flex justify-between font-mono text-[11px]">
                <span className="text-slate-400">SESSION ID:</span>
                <strong className="text-white font-bold">{sessionId}</strong>
              </div>
              <div className="flex justify-between font-mono text-[11px]">
                <span className="text-slate-400">DIALOGUE POLICY:</span>
                <span className="text-teal-300 font-bold">PPO Adaptive State Machine</span>
              </div>
              <div className="flex justify-between font-mono text-[11px]">
                <span className="text-slate-400">INTERACTION MODE:</span>
                <span className="text-emerald-300 font-bold">Speech-Only (No Text Input)</span>
              </div>
              <p className="text-[11px] text-slate-400 leading-snug pt-1 border-t border-[#173833]/80">
                To answer NOVA, press and hold <kbd className="px-1.5 py-0.5 bg-teal-950 text-white border border-teal-800 rounded font-mono font-bold">SPACE</kbd> anywhere on this screen or click the microphone button below.
              </p>
            </div>
          </div>

          <div className="pt-2 border-t border-[#173833] flex items-center justify-between">
            <span className="text-[10px] text-slate-500 font-mono">NOVA Multi-Modal Study v1.0</span>
            <button
              onClick={handleFinishSession}
              className="px-3 py-1 bg-rose-950/80 hover:bg-rose-900 border border-rose-700/60 text-rose-200 rounded text-xs font-mono transition"
            >
              End Session &amp; Submit
            </button>
          </div>
        </div>

        {/* Bottom Interaction Console — Pure Push-to-Talk Speech Interface */}
        <div className="absolute bottom-6 inset-x-0 z-20 flex flex-col items-center gap-3 px-6 pointer-events-none">
          {/* Audio Waveform / Recording Indicator */}
          {interactionState === "recording" && (
            <div className="pointer-events-auto flex items-center gap-3 bg-rose-950/95 border border-rose-700/80 px-6 py-2.5 rounded-full shadow-2xl text-rose-100 text-xs font-mono backdrop-blur-md animate-pulse">
              <span className="w-3 h-3 rounded-full bg-rose-500 animate-ping" />
              <span className="font-bold">LISTENING ({recordingSeconds}s)</span>
              <span>&bull; Release SPACEBAR or button to submit</span>
              <div
                className="h-2.5 bg-rose-500 rounded-full transition-all duration-75"
                style={{ width: `${Math.max(16, Math.min(120, micLevel * 240))}px` }}
              />
            </div>
          )}

          {/* Clear Error Notice with Retry */}
          {micError && (
            <div className="pointer-events-auto bg-rose-950/95 border border-rose-700/80 text-rose-200 px-5 py-2 rounded-xl text-xs font-mono flex items-center gap-3 backdrop-blur-md shadow-xl">
              <AlertCircle className="w-4 h-4 text-rose-400" />
              <span>Microphone Notice: {micError}</span>
              <button
                onClick={handleStartSpeaking}
                className="px-2.5 py-1 bg-rose-800 hover:bg-rose-700 text-white rounded font-bold text-[11px] transition"
              >
                Retry Mic
              </button>
            </div>
          )}

          {/* Single Clear Push-to-Talk Microphone Control */}
          <div className="pointer-events-auto flex flex-col items-center gap-2">
            <button
              onMouseDown={handleStartSpeaking}
              onMouseUp={handleStopSpeaking}
              onTouchStart={handleStartSpeaking}
              onTouchEnd={handleStopSpeaking}
              disabled={interactionState === "processing"}
              className={`h-14 px-8 rounded-2xl font-bold text-sm flex items-center gap-3 shadow-2xl transition-all select-none ${
                interactionState === "recording"
                  ? "bg-rose-600 text-white shadow-rose-600/50 ring-4 ring-rose-500/40 scale-105"
                  : interactionState === "processing"
                  ? "bg-slate-800 text-slate-400 cursor-not-allowed border border-slate-700"
                  : "bg-emerald-600 hover:bg-emerald-500 text-white shadow-emerald-600/40 border border-emerald-400/40 hover:scale-105 active:scale-95"
              }`}
            >
              {interactionState === "recording" ? (
                <MicOff className="w-5 h-5 text-white" />
              ) : (
                <Mic className="w-5 h-5 text-emerald-200" />
              )}
              <span>
                {interactionState === "recording"
                  ? "Release to Submit Turn"
                  : interactionState === "processing"
                  ? "Processing Speech..."
                  : "Hold to Talk (or Hold SPACEBAR)"}
              </span>
            </button>

            {/* Instruction Badge */}
            <div className="text-[11px] font-mono text-teal-300/80 bg-black/60 px-3 py-1 rounded-full border border-teal-900/40 backdrop-blur-sm">
              Press and hold <kbd className="px-1.5 py-0.5 bg-teal-900/60 text-white rounded font-bold border border-teal-700/60">SPACE</kbd> anywhere on this page to speak
            </div>
          </div>

          {/* Privacy Disclaimer */}
          <p className="pointer-events-auto text-[11px] text-slate-400 text-center max-w-xl font-sans mt-1">
            Speech-only research interaction mode. Audio and facial movements are analyzed solely for non-clinical observational metrics.
          </p>
        </div>
      </main>

      {/* Session Completion Overlay Modal */}
      {sessionCompleted && (
        <div className="fixed inset-0 bg-black/85 flex items-center justify-center z-50 p-6 backdrop-blur-sm">
          <div className="bg-[#0D2420] border border-[#1C4E46] rounded-2xl p-8 max-w-md text-center shadow-2xl space-y-4">
            <CheckCircle className="w-14 h-14 text-emerald-400 mx-auto" />
            <h2 className="text-xl font-bold text-white">Session Completed</h2>
            <p className="text-sm text-teal-200 leading-relaxed">
              Thank you for participating in the NOVA multimodal research study. Your interaction data has been saved and submitted to the researcher console.
            </p>
            <div className="pt-2">
              <button
                onClick={() => {
                  if (onExit) onExit();
                  else window.close();
                }}
                className="w-full py-2.5 px-4 bg-teal-700 hover:bg-teal-600 text-white rounded-xl font-medium transition"
              >
                Close Portal Window
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
