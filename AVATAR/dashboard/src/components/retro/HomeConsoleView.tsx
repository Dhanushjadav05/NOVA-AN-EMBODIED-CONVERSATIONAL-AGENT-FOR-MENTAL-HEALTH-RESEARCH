import React, { useState, useEffect } from "react";
import { RetroWindow } from "./RetroWindow";
import { LiveSessionWindow } from "./LiveSessionWindow";
import { RealtimeAnalysisWindow } from "./RealtimeAnalysisWindow";
import { MultimodalSignalsRow } from "./MultimodalSignalsRow";
import { SessionTimelineWindow } from "./SessionTimelineWindow";
import { ModelOutputsWindow } from "./ModelOutputsWindow";
import { ResearcherNotesWindow } from "./ResearcherNotesWindow";
import type {
  SessionSummary,
  TimelineSignalPoint,
  ParticipantRecord,
} from "../../api";
import { api, wsManager } from "../../api";

interface HomeConsoleViewProps {
  session: SessionSummary | null;
  sessions?: SessionSummary[];
  participants?: ParticipantRecord[];
  selectedParticipant?: ParticipantRecord | null;
  signals: TimelineSignalPoint[];
  onRefreshData?: () => void;
  onAddNewParticipant?: () => void;
  onSelectExistingParticipant?: () => void;
  onOpenParticipantProfile?: (participantId?: string) => void;
  onStartNewSessionWizard?: () => void;
  onOpenSessionHistory?: () => void;
  onSelectSession?: (s: SessionSummary) => void;
  onOpenReportModal?: (s: SessionSummary) => void;
  researcherId?: string;
}

export const HomeConsoleView: React.FC<HomeConsoleViewProps> = ({
  session,
  sessions = [],
  participants = [],
  selectedParticipant,
  signals,
  onRefreshData,
  onAddNewParticipant,
  onSelectExistingParticipant,
  onOpenParticipantProfile,
  onStartNewSessionWizard,
  onOpenSessionHistory,
  onSelectSession,
  onOpenReportModal,
  researcherId = "RES-NOVA-01",
}) => {
  const [showRecentActivity, setShowRecentActivity] = useState(false);
  const [confirmEndHomeSession, setConfirmEndHomeSession] = useState(false);

  const [activeQuestion, setActiveQuestion] = useState(
    "How have you been feeling overall this week? You can take your time to share."
  );
  const [activeQuestionId, setActiveQuestionId] = useState("Q_RAP_01");

  const [transcriptHistory, setTranscriptHistory] = useState<
    Array<{ sender: "NOVA" | "You"; text: string; time: string; isAudio?: boolean }>
  >([
    {
      sender: "NOVA",
      text: "How have you been feeling overall this week?",
      time: "10:18 AM",
    },
  ]);

  const [biomarkers, setBiomarkers] = useState<{
    stress?: number;
    anxiety?: number;
    arousal?: number;
    engagement?: number;
    positiveAffect?: number;
    overallState?: string;
    confidence?: number;
    dataQuality?: string;
  }>({
    overallState: "Awaiting Turn",
    dataQuality: "Standby",
  });

  const [vocalFeatures, setVocalFeatures] = useState<Record<string, number>>({});
  const [gazeFeatures, setGazeFeatures] = useState<Record<string, any>>({});
  const [faceFeatures, setFaceFeatures] = useState<Record<string, any>>({});
  const [attentionWeights, setAttentionWeights] = useState<Record<string, number>>({
    text: 0.25,
    voice: 0.25,
    face: 0.25,
    gaze: 0.25,
  });
  const [unimodalPredictions, setUnimodalPredictions] = useState<
    Array<{ model: string; prediction: string; confidence: number; highlight?: boolean }>
  >([
    { model: "Voice Model (nova_audio_baseline)", prediction: "Normal Range", confidence: 0.74 },
    { model: "Face Model (best_model.joblib)", prediction: "Nominal Expression", confidence: 0.68 },
    { model: "Gaze Model (nova_gaze_baseline)", prediction: "Attentional Focus", confidence: 0.71 },
    { model: "Multimodal Transformer Fusion", prediction: "Nominal Affect", confidence: 0.82, highlight: true },
  ]);

  const [currentTranscript, setCurrentTranscript] = useState("");
  const [isAudioSpeech, setIsAudioSpeech] = useState(false);
  const [isCameraActive, setIsCameraActive] = useState(false);
  const [latestCameraFrameUrl, setLatestCameraFrameUrl] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  // Real summary counters from backend/storage
  const totalParticipantsCount = participants.length;
  const totalSessionsCount = sessions.length;
  const completedSessionsCount = sessions.filter((s) => s.status === "completed").length;
  const reviewOrIncompleteCount = sessions.filter(
    (s) => s.status !== "completed" || s.turn_count === 0
  ).length;

  const applyCameraData = (data: { metrics?: any; signal_point?: any; frame_image?: string; dataUrl?: string }) => {
    setIsCameraActive(true);
    if (data.frame_image) {
      setLatestCameraFrameUrl(data.frame_image);
    } else if (data.dataUrl) {
      setLatestCameraFrameUrl(data.dataUrl);
    }
    const metrics = data.metrics || {};
    const sp = data.signal_point || {};

    // 1. Action Units
    const aus: Record<string, number> = sp.aus || {};
    if (Object.keys(aus).length === 0) {
      Object.keys(metrics).forEach((k) => {
        if (k.startsWith("AU")) {
          aus[k] = Number(metrics[k]);
        }
      });
    }

    const auDistress =
      sp.facial_distress !== undefined
        ? Number(sp.facial_distress)
        : Number(
            (
              (Number(aus.AU01_r || aus.AU01 || 0) +
                Number(aus.AU04_r || aus.AU04 || 0) * 1.2 +
                Number(aus.AU15_r || aus.AU15 || 0)) /
              5.0
            ).toFixed(3)
          );

    setFaceFeatures({
      action_units: aus,
      au_distress_activation: auDistress,
    });

    // 2. Gaze & Head
    const gazePitch = Number(metrics.gaze_pitch || metrics.pitch || 0);
    const gazeYaw = Number(metrics.gaze_yaw || metrics.yaw || 0);
    const radYaw = (gazeYaw * Math.PI) / 180;
    const radPitch = (gazePitch * Math.PI) / 180;
    const gazeX = Math.sin(radYaw);
    const gazeY = Math.sin(radPitch);
    const gazeZ = Math.cos(radYaw);

    const gazeAversion =
      sp.gaze_aversion !== undefined
        ? Number(sp.gaze_aversion)
        : Math.min(1.0, (Math.abs(gazeYaw) + Math.abs(gazePitch)) / 35.0);

    const blinkRate = Number(metrics.blink_rate || 16.5);
    const pupilDiam = Number(metrics.pupil_diameter || 3.3);

    setGazeFeatures({
      gaze_direction: { x: gazeX, y: gazeY, z: gazeZ },
      gaze_aversion_index: Number(gazeAversion.toFixed(3)),
      blink_rate: blinkRate,
      pupil_diameter: pupilDiam,
    });

    // 3. Dynamically update Biomarkers from continuous live optical tracking
    setBiomarkers((prev) => {
      const prevStress = prev.stress ?? 0.35;
      const prevAnxiety = prev.anxiety ?? 0.30;
      const stress = Number((prevStress * 0.7 + auDistress * 0.3).toFixed(2));
      const anxiety = Number((prevAnxiety * 0.7 + gazeAversion * 0.3).toFixed(2));
      const arousal = Number((auDistress * 0.6 + 0.2).toFixed(2));
      const engagement = Number(Math.max(0.2, 1 - gazeAversion * 0.7).toFixed(2));
      const positiveAffect = Number(Math.max(0.1, 0.7 - auDistress * 0.6).toFixed(2));

      return {
        ...prev,
        stress,
        anxiety,
        arousal,
        engagement,
        positiveAffect,
        overallState:
          stress > 0.65
            ? "Elevated Biomarker Distress"
            : stress > 0.35
            ? "Moderate Biomarker Distress"
            : "Nominal Affective State",
        confidence: prev.confidence ?? 0.85,
        dataQuality: "Good (Live Optical Stream)",
      };
    });
  };

  // Load existing session history on mount or when session changes
  useEffect(() => {
    if (!session) return;

    api
      .getReplay(session.id)
      .then((replay) => {
        if (replay && replay.turns && replay.turns.length > 0) {
          const history: Array<{
            sender: "NOVA" | "You";
            text: string;
            time: string;
            isAudio?: boolean;
          }> = [];

          replay.turns.forEach((t) => {
            const timeStr = t.timestamp
              ? new Date(t.timestamp).toLocaleTimeString([], {
                  hour: "2-digit",
                  minute: "2-digit",
                })
              : "00:00";

            const vFeats = t.observations?.voice?.features || {};
            const isAudioTurn = vFeats.f0_mean !== undefined;

            if (t.transcript) {
              history.push({
                sender: "You",
                text: t.transcript,
                time: timeStr,
                isAudio: isAudioTurn,
              });
            }
            if (t.decision?.question_text) {
              history.push({
                sender: "NOVA",
                text: t.decision.question_text,
                time: timeStr,
              });
            }
          });

          if (history.length > 0) {
            setTranscriptHistory(history);
            const lastTurn = replay.turns[replay.turns.length - 1];
            if (lastTurn.transcript) {
              setCurrentTranscript(lastTurn.transcript);
            }
            if (lastTurn.decision?.question_text) {
              setActiveQuestion(lastTurn.decision.question_text);
            }
            if (lastTurn.decision?.action_id) {
              setActiveQuestionId(lastTurn.decision.action_id);
            }

            // Populate telemetry from last turn
            const vf = lastTurn.observations?.voice?.features;
            if (vf && Object.keys(vf).length > 0) {
              setVocalFeatures(vf);
              setIsAudioSpeech(true);
            }
            const gf = lastTurn.observations?.gaze?.features;
            if (gf && Object.keys(gf).length > 0) setGazeFeatures(gf);
            const ff = lastTurn.observations?.face?.features;
            if (ff && Object.keys(ff).length > 0) setFaceFeatures(ff);
            if (lastTurn.fusion?.attention_weights) {
              setAttentionWeights(lastTurn.fusion.attention_weights);
            }
            if (lastTurn.biomarkers && Object.keys(lastTurn.biomarkers).length > 0) {
              setBiomarkers(lastTurn.biomarkers);
            }
            if (lastTurn.unimodal_predictions && lastTurn.unimodal_predictions.length > 0) {
              setUnimodalPredictions(lastTurn.unimodal_predictions);
            }
          }
        }
      })
      .catch((err) => console.warn("Failed to load session replay turns:", err));

    // Fetch latest stored camera frame from backend immediately
    fetch(`http://localhost:8000/session/${session.id}/camera/latest`)
      .then((res) => res.json())
      .then((data) => {
        if (data && data.has_frame && data.frame_image) {
          setLatestCameraFrameUrl(data.frame_image);
          if (data.metrics || data.signal_point) {
            applyCameraData(data);
          }
        }
      })
      .catch(() => {});

    // Connect BroadcastChannel for zero-latency cross-tab camera frames
    let bc: BroadcastChannel | null = null;
    let globalBc: BroadcastChannel | null = null;
    try {
      bc = new BroadcastChannel(`nova_camera_feed_${session.id}`);
      bc.onmessage = (ev) => {
        if (ev.data) {
          if (ev.data.type === "frame" && ev.data.dataUrl) {
            setLatestCameraFrameUrl(ev.data.dataUrl);
          }
          applyCameraData(ev.data);
        }
      };
      globalBc = new BroadcastChannel("nova_camera_feed_active");
      globalBc.onmessage = (ev) => {
        if (ev.data) {
          if (ev.data.type === "frame" && ev.data.dataUrl) {
            setLatestCameraFrameUrl(ev.data.dataUrl);
          }
          applyCameraData(ev.data);
        }
      };
    } catch (e) {
      console.warn("[HomeConsole] BroadcastChannel init note:", e);
    }

    // Subscribe to WebSocket updates for real-time turns AND live camera features
    const unsubscribe = wsManager.subscribe((msg: any) => {
      if (msg.type === "turn_completed" && msg.data) {
        applyTurnData(msg.data);
      } else if (msg.type === "camera_features") {
        if (msg.frame_image) {
          setLatestCameraFrameUrl(msg.frame_image);
        }
        applyCameraData(msg);
      }
    });

    return () => {
      if (bc) bc.close();
      if (globalBc) globalBc.close();
      unsubscribe();
    };
  }, [session?.id]);

  const applyTurnData = (turnRes: any) => {
    const timeNow = new Date().toLocaleTimeString([], {
      hour: "2-digit",
      minute: "2-digit",
    });
    const isSpeech =
      turnRes.input_source === "speech" ||
      turnRes.asr_source === "whisper" ||
      !!turnRes.acoustic_details;
    setIsAudioSpeech(isSpeech);

    const userText = turnRes.transcript || turnRes.user_transcript || "";
    if (userText) {
      setCurrentTranscript(userText);
      setTranscriptHistory((prev) => [
        ...prev,
        { sender: "You", text: userText, time: timeNow, isAudio: isSpeech },
      ]);
    }

    const nextText = turnRes.next_action?.text || turnRes.response?.text || "";
    if (nextText) {
      setActiveQuestion(nextText);
      setActiveQuestionId(
        turnRes.next_action?.question_id ||
          turnRes.next_action?.action_id ||
          activeQuestionId
      );
      setTranscriptHistory((prev) => [
        ...prev,
        { sender: "NOVA", text: nextText, time: timeNow },
      ]);
    }

    if (turnRes.acoustic_details) {
      setVocalFeatures(turnRes.acoustic_details);
    }
    if (turnRes.gaze_details) {
      setGazeFeatures(turnRes.gaze_details);
    }
    if (turnRes.face_details) {
      setFaceFeatures(turnRes.face_details);
    }
    if (turnRes.fusion_output?.attention_weights) {
      setAttentionWeights(turnRes.fusion_output.attention_weights);
    }
    if (turnRes.unimodal_predictions) {
      setUnimodalPredictions(turnRes.unimodal_predictions);
    }

    if (turnRes.biomarkers) {
      setBiomarkers(turnRes.biomarkers);
    }
  };

  // Handler for manual typed message
  const handleSendMessage = async (text: string) => {
    if (!session || submitting) return;
    setSubmitting(true);

    try {
      const requestId = `req_text_${Date.now()}_${Math.random()
        .toString(36)
        .substring(2, 8)}`;
      const turnRes = await api.submitTurn(session.id, {
        transcript_override: text,
        turn_index: transcriptHistory.length + 1,
        question_id_answered: activeQuestionId,
        input_source: "manual_text",
        request_id: requestId,
      });

      applyTurnData(turnRes);
      onRefreshData?.();
    } catch (err) {
      console.error("Error submitting manual text in retro console:", err);
    } finally {
      setSubmitting(false);
    }
  };

  // Handler for recorded audio submission (from Speak button)
  const handleSendAudio = async (audioBlob: Blob) => {
    if (!session || submitting) return;
    setSubmitting(true);

    try {
      const requestId = `req_audio_${Date.now()}_${Math.random()
        .toString(36)
        .substring(2, 8)}`;
      const turnRes = await api.submitTurnAudio(session.id, audioBlob, {
        turn_index: transcriptHistory.length + 1,
        question_id_answered: activeQuestionId,
        request_id: requestId,
      });

      applyTurnData(turnRes);
      onRefreshData?.();
    } catch (err) {
      console.error("Error submitting speech audio in retro console:", err);
    } finally {
      setSubmitting(false);
    }
  };

  const handleEndSession = async () => {
    if (!session || submitting) return;
    setConfirmEndHomeSession(true);
  };

  const confirmAndFinalizeSession = async () => {
    if (!session) return;
    setConfirmEndHomeSession(false);
    try {
      await api.endSession(session.id);
      onRefreshData?.();
      onOpenReportModal?.({
        ...session,
        status: "completed",
        ended_at: new Date().toISOString(),
      });
    } catch (err) {
      console.error("Error ending session:", err);
    }
  };

  return (
    <div className="flex flex-col gap-2 pb-14 text-left">
      {/* =====================================================================
          0. RESEARCHER WORKFLOW COMMAND CENTER (Dashboard Home Entry Hub)
         ===================================================================== */}
      <RetroWindow
        title="Dashboard Home — Researcher Workflow &amp; Participant Command Center"
        icon={<span>&#128203;</span>}
      >
        <div className="retro-inset bg-[#FFFDF6] p-2.5 space-y-2 text-xs text-[#211F1A]">
          {/* Top Row: Primary Choose Action Buttons + Real Summary Counters */}
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-2 items-center">
            {/* Primary Workflow Actions */}
            <div className="xl:col-span-6 flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                onClick={onAddNewParticipant}
                className="retro-button px-3 py-1.5 font-bold text-xs bg-[#DCEEE8] text-[#073E3B] border-[#073E3B]"
              >
                + Add New Participant
              </button>
              <button
                type="button"
                onClick={onSelectExistingParticipant}
                className="retro-button px-3 py-1.5 font-bold text-xs text-[#073E3B]"
              >
                &#128100; Select Existing Participant
              </button>
              <button
                type="button"
                onClick={() =>
                  onOpenParticipantProfile?.(
                    selectedParticipant?.id || session?.participant_id
                  )
                }
                className="retro-button px-2.5 py-1.5 font-bold text-xs text-[#211F1A]"
              >
                Participant Profile ({selectedParticipant?.id || session?.participant_id || "P_0012"})
              </button>
              <button
                type="button"
                onClick={onStartNewSessionWizard}
                className="retro-button px-2.5 py-1.5 font-bold text-xs text-[#073E3B]"
              >
                &#9654; Start New Session
              </button>
              <button
                type="button"
                onClick={onOpenSessionHistory}
                className="retro-button px-2.5 py-1.5 text-xs text-[#211F1A]"
              >
                &#128194; Session History
              </button>
              {session && (
                <>
                  <button
                    type="button"
                    onClick={() => {
                      const portalUrl = `${window.location.origin}/participant-session/${session?.id || "P_0001"}`;
                      window.open(portalUrl, "_blank");
                    }}
                    className="retro-button px-2.5 py-1.5 font-bold text-xs bg-[#073E3B] text-white hover:bg-[#0B534E]"
                    title="Open participant-facing Unity avatar portal in a separate tab or window"
                  >
                    &#128065; Participant Portal (New Tab)
                  </button>
                  <button
                    type="button"
                    onClick={() => onOpenReportModal?.(session)}
                    className="retro-button px-2.5 py-1.5 font-bold text-xs text-[#073E3B]"
                  >
                    &#128196; HTML Report
                  </button>
                </>
              )}
              <button
                type="button"
                onClick={() => setShowRecentActivity(!showRecentActivity)}
                className="retro-button px-2 py-1.5 text-[11px] text-[#453E32]"
              >
                {showRecentActivity ? "Hide Recent Activity" : "Recent Activity Table"}
              </button>
            </div>

            {/* 4 Real Summary Counters from Backend/Storage */}
            <div className="xl:col-span-6 grid grid-cols-2 sm:grid-cols-4 gap-1.5 font-mono">
              <div className="retro-inset bg-[#E8DFCB] px-2 py-1 flex items-center justify-between">
                <span className="text-[10px] text-[#686253] font-sans">Participants:</span>
                <strong className="text-xs text-[#073E3B]" data-testid="counter-participants">
                  {totalParticipantsCount}
                </strong>
              </div>
              <div className="retro-inset bg-[#E8DFCB] px-2 py-1 flex items-center justify-between">
                <span className="text-[10px] text-[#686253] font-sans">Total Sessions:</span>
                <strong className="text-xs text-[#073E3B]" data-testid="counter-sessions">
                  {totalSessionsCount}
                </strong>
              </div>
              <div className="retro-inset bg-[#E8DFCB] px-2 py-1 flex items-center justify-between">
                <span className="text-[10px] text-[#686253] font-sans">Completed:</span>
                <strong className="text-xs text-emerald-800" data-testid="counter-completed">
                  {completedSessionsCount}
                </strong>
              </div>
              <div className="retro-inset bg-[#E8DFCB] px-2 py-1 flex items-center justify-between">
                <span className="text-[10px] text-[#686253] font-sans">Needs Review:</span>
                <strong className="text-xs text-amber-800" data-testid="counter-review">
                  {reviewOrIncompleteCount}
                </strong>
              </div>
            </div>
          </div>

          {/* Inline End Session Confirmation Banner when triggered from Home Live Window */}
          {confirmEndHomeSession && session && (
            <div className="p-2 bg-amber-100 border border-amber-600 flex flex-wrap items-center justify-between gap-2 text-xs">
              <span>
                <strong>Confirm End Session:</strong> Finalize session{" "}
                <strong className="font-mono">{session.id}</strong> for participant{" "}
                <strong className="font-mono">{session.participant_id}</strong> and generate HTML Research Report?
              </span>
              <div className="flex gap-1.5">
                <button
                  type="button"
                  onClick={confirmAndFinalizeSession}
                  className="retro-button px-3 py-1 font-bold text-xs bg-[#073E3B] text-white"
                >
                  Confirm End &amp; Generate HTML Report
                </button>
                <button
                  type="button"
                  onClick={() => setConfirmEndHomeSession(false)}
                  className="retro-button px-2.5 py-1 text-xs"
                >
                  Cancel
                </button>
              </div>
            </div>
          )}

          {/* Expandable Recent Session Activity Table */}
          {showRecentActivity && (
            <div className="retro-inset bg-[#E8DFCB] p-2 space-y-1.5">
              <div className="flex items-center justify-between text-[11px] font-mono text-[#073E3B] font-bold">
                <span>RECENT RESEARCH SESSION ACTIVITY (REAL DATABASE RECORDS)</span>
                <span>Logged Researcher: {researcherId}</span>
              </div>
              <div className="overflow-x-auto max-h-36 overflow-y-auto">
                <table className="w-full border-collapse text-[11px] bg-[#FFFDF6]">
                  <thead>
                    <tr className="bg-[#E8DFCB] text-[#073E3B] font-mono text-[10px] uppercase">
                      <th className="border border-[#8C8472] px-2 py-1 text-left">Session ID</th>
                      <th className="border border-[#8C8472] px-2 py-1 text-left">Participant</th>
                      <th className="border border-[#8C8472] px-2 py-1 text-center">Status</th>
                      <th className="border border-[#8C8472] px-2 py-1 text-center">Turns</th>
                      <th className="border border-[#8C8472] px-2 py-1 text-left">Started</th>
                      <th className="border border-[#8C8472] px-2 py-1 text-right">Quick Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {sessions.slice(0, 8).map((s) => (
                      <tr key={s.id} className="odd:bg-[#FFFDF6] even:bg-[#F5EFE0]">
                        <td className="border border-[#8C8472] px-2 py-1 font-mono font-bold text-[#073E3B]">
                          {s.id}
                        </td>
                        <td className="border border-[#8C8472] px-2 py-1 font-mono">
                          {s.participant_id}
                        </td>
                        <td className="border border-[#8C8472] px-2 py-1 text-center uppercase font-mono text-[10px]">
                          {s.status}
                        </td>
                        <td className="border border-[#8C8472] px-2 py-1 text-center font-mono">
                          {s.turn_count}
                        </td>
                        <td className="border border-[#8C8472] px-2 py-1 font-mono text-[10px]">
                          {s.started_at
                            ? new Date(s.started_at).toLocaleString([], {
                                month: "short",
                                day: "2-digit",
                                hour: "2-digit",
                                minute: "2-digit",
                              })
                            : "Not started"}
                        </td>
                        <td className="border border-[#8C8472] px-2 py-1 text-right">
                          <div className="flex justify-end gap-1">
                            <button
                              type="button"
                              onClick={() => onSelectSession?.(s)}
                              className="retro-button px-2 py-0.5 text-[10px]"
                            >
                              Focus
                            </button>
                            <button
                              type="button"
                              onClick={() => onOpenParticipantProfile?.(s.participant_id)}
                              className="retro-button px-2 py-0.5 text-[10px]"
                            >
                              Profile
                            </button>
                            <button
                              type="button"
                              onClick={() => onOpenReportModal?.(s)}
                              className="retro-button px-2 py-0.5 text-[10px] font-bold text-[#073E3B]"
                            >
                              Report
                            </button>
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      </RetroWindow>

      {/* 1. TOP ROW: Live Research Session (left) & Real-time Analysis (right) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-2 items-stretch">
        <div className="lg:col-span-7">
          <LiveSessionWindow
            session={session}
            activeQuestionText={activeQuestion}
            transcriptHistory={transcriptHistory}
            onSendMessage={handleSendMessage}
            onSendAudio={handleSendAudio}
            onEndSession={handleEndSession}
            onSessionCreatedFromUnity={(unitySessionId) => {
              console.log("[HomeConsole] Unity created/synced session:", unitySessionId);
              api.getSessionDetail(unitySessionId).then((sess) => {
                if (sess && onSelectSession) {
                  onSelectSession(sess);
                }
              }).catch(() => {
                onRefreshData?.();
              });
            }}
            submitting={submitting}
          />
        </div>
        <div className="lg:col-span-5">
          <RealtimeAnalysisWindow
            biomarkers={biomarkers}
            facialAus={faceFeatures.action_units}
            vocalFeatures={vocalFeatures}
            gazeFeatures={gazeFeatures}
            attentionWeights={attentionWeights}
          />
        </div>
      </div>

      {/* 2. MIDDLE ROW: Multimodal Signals Row (4 Windows) */}
      <MultimodalSignalsRow
        currentTranscript={currentTranscript}
        acousticDetails={vocalFeatures}
        gazeDetails={gazeFeatures}
        faceDetails={faceFeatures}
        isAudioSpeech={isAudioSpeech}
        isCameraActive={isCameraActive}
        cameraFrameUrl={latestCameraFrameUrl}
      />

      {/* 3. BOTTOM ROW: Session Timeline, Model Outputs, and Researcher Notes */}
      <div className="grid grid-cols-1 md:grid-cols-12 gap-2 items-stretch">
        <div className="md:col-span-5">
          <SessionTimelineWindow signals={signals} />
        </div>
        <div className="md:col-span-4">
          <ModelOutputsWindow unimodalPredictions={unimodalPredictions} />
        </div>
        <div className="md:col-span-3">
          <ResearcherNotesWindow session={session} />
        </div>
      </div>
    </div>
  );
};
