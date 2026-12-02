import json
import datetime
import logging
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Optional

from app.config import settings

logger = logging.getLogger(__name__)

class ReportGeneratorService:
    def __init__(self):
        self.results_dir = settings.SESSION_RESULTS_DIR
        self.results_dir.mkdir(parents=True, exist_ok=True)

    def generate_session_report(
        self,
        session_id: str,
        session_metadata: Dict[str, Any],
        turns_data: List[Dict[str, Any]],
        audio_features: Optional[Dict[str, float]] = None,
        audio_prediction: Optional[Dict[str, Any]] = None,
        face_features: Optional[Dict[str, float]] = None,
        face_prediction: Optional[Dict[str, Any]] = None,
        gaze_features: Optional[Dict[str, float]] = None,
        gaze_prediction: Optional[Dict[str, Any]] = None,
        fusion_result: Optional[Dict[str, Any]] = None,
        rl_history: Optional[List[Dict[str, Any]]] = None,
        camera_stats: Optional[Dict[str, Any]] = None
    ) -> Path:
        """
        Generates structured session artifacts and compiles a standalone HTML report.
        """
        session_folder = self.results_dir / session_id
        session_folder.mkdir(parents=True, exist_ok=True)

        # 1. Save session.json
        with open(session_folder / "session.json", "w", encoding="utf-8") as f:
            json.dump(session_metadata, f, indent=2, default=str)

        # 2. Save turns.json
        with open(session_folder / "turns.json", "w", encoding="utf-8") as f:
            json.dump(turns_data, f, indent=2, default=str)

        # 3. Save feature CSVs if available
        if audio_features:
            pd.DataFrame([audio_features]).to_csv(session_folder / "audio_features.csv", index=False)
        if face_features:
            pd.DataFrame([face_features]).to_csv(session_folder / "face_features.csv", index=False)
        if gaze_features:
            pd.DataFrame([gaze_features]).to_csv(session_folder / "gaze_features.csv", index=False)

        # 4. Save fusion_results.json
        if fusion_result:
            with open(session_folder / "fusion_results.json", "w", encoding="utf-8") as f:
                json.dump(fusion_result, f, indent=2, default=str)

        # 5. Save rl_history.json
        if rl_history:
            with open(session_folder / "rl_history.json", "w", encoding="utf-8") as f:
                json.dump(rl_history, f, indent=2, default=str)

        # 6. Save processing_log.json
        proc_log = {
            "session_id": session_id,
            "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "turn_count": len(turns_data),
            "camera_stats": camera_stats or {},
            "audio_model_status": audio_prediction.get("status") if audio_prediction else "not_run",
            "face_model_status": face_prediction.get("status") if face_prediction else "not_run",
            "gaze_model_status": gaze_prediction.get("status") if gaze_prediction else "not_run",
            "fusion_status": fusion_result.get("status") if fusion_result else "not_run",
            "rl_status": "active" if rl_history else "none"
        }
        with open(session_folder / "processing_log.json", "w", encoding="utf-8") as f:
            json.dump(proc_log, f, indent=2, default=str)

        # 7. Compile report.html
        html_content = self._build_html_report(
            session_id=session_id,
            meta=session_metadata,
            turns=turns_data,
            audio_feat=audio_features,
            audio_pred=audio_prediction,
            face_feat=face_features,
            face_pred=face_prediction,
            gaze_feat=gaze_features,
            gaze_pred=gaze_prediction,
            fusion=fusion_result,
            rl=rl_history,
            cam_stats=camera_stats
        )

        report_file = session_folder / "report.html"
        with open(report_file, "w", encoding="utf-8") as f:
            f.write(html_content)

        # Update index.html
        self._update_index_html()

        logger.info(f"[REPORT] Generated session report: {report_file}")
        return report_file

    def _build_html_report(
        self,
        session_id: str,
        meta: Dict[str, Any],
        turns: List[Dict[str, Any]],
        audio_feat: Optional[Dict[str, float]],
        audio_pred: Optional[Dict[str, Any]],
        face_feat: Optional[Dict[str, float]],
        face_pred: Optional[Dict[str, Any]],
        gaze_feat: Optional[Dict[str, float]],
        gaze_pred: Optional[Dict[str, Any]],
        fusion: Optional[Dict[str, Any]],
        rl: Optional[List[Dict[str, Any]]],
        cam_stats: Optional[Dict[str, Any]] = None
    ) -> str:
        
        research_id = meta.get("research_id", "N/A")
        duration_sec = meta.get("duration_seconds", 0.0)
        total_turns = len(turns)
        created_at = meta.get("created_at", "")
        ended_at = meta.get("ended_at", "")

        # Camera stats
        c_stats = cam_stats or {}
        c_total = c_stats.get("total_frames", 0)
        c_valid = c_stats.get("valid_frames", 0)
        c_rate = c_stats.get("face_detection_rate", 0.0)

        # RL table rows
        rl_rows = ""
        if rl:
            for item in rl:
                rew = item.get("reward", {})
                rew_tot = rew.get("total_reward", "0.0")
                rl_rows += f"""
                <tr>
                    <td><strong>#{item.get('turn_number')}</strong></td>
                    <td><code>{item.get('question_id')}</code></td>
                    <td><span class="badge topic">{item.get('topic', '')}</span></td>
                    <td>{item.get('question_text', '')}</td>
                    <td><span class="badge method">{item.get('selection_method', '')}</span></td>
                    <td><strong>{rew_tot}</strong></td>
                    <td><em>\"{item.get('user_transcript', '')}\"</em></td>
                </tr>
                """
        else:
            rl_rows = "<tr><td colspan='7' style='text-align:center;'>No RL question selection records recorded.</td></tr>"

        # Turns summary
        turns_html = ""
        for t in turns:
            turns_html += f"""
            <div class="turn-card">
                <div class="turn-header">
                    <span>Turn #{t.get('turn_number')} (Processing Time: {t.get('processing_time_seconds', 0):.2f}s)</span>
                    <span class="badge expr">{t.get('facial_expression', 'neutral')}</span>
                </div>
                <div class="dialogue-box">
                    <p><strong>Participant:</strong> \"{t.get('user_transcript', '')}\"</p>
                    <p><strong>Nova:</strong> \"{t.get('avatar_text', '')}\"</p>
                </div>
            </div>
            """

        # Fusion summary
        fusion_html = ""
        if fusion and fusion.get("available"):
            mods = ", ".join(fusion.get("modalities_used", [])) or "None"
            f_vec = fusion.get("fused_embedding", [])
            vec_sample = ", ".join([f"{v:.3f}" for v in f_vec[:8]]) + ("..." if len(f_vec) > 8 else "")
            probs = fusion.get("probabilities", {})
            mask = fusion.get("missing_modality_mask", {})
            dims = fusion.get("received_dimensions", {})
            
            mask_str = ", ".join([f"{k}: {'MISSING' if v else 'VALID'}" for k, v in mask.items()]) if mask else "None"
            dims_str = f"Audio: {dims.get('audio', 0)}D, Face: {dims.get('face', 0)}D, Gaze: {dims.get('gaze', 0)}D"

            fusion_html = f"""
            <div class="card">
                <h3>Multimodal Fusion Transformer</h3>
                <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 12px; margin-top: 8px;">
                    <div>
                        <p><strong>Model Version:</strong> <code>{fusion.get('model_version')}</code> ({'TRAINED' if fusion.get('is_trained') else 'UNTRAINED BASELINE'})</p>
                        <p><strong>Modalities Fused:</strong> <span class="badge success">{mods}</span> (Count: {fusion.get('modality_count')}/3)</p>
                        <p><strong>Input Dimensions:</strong> {dims_str}</p>
                    </div>
                    <div>
                        <p><strong>Modality Mask:</strong> <code>{mask_str}</code></p>
                        <p><strong>Probabilities:</strong> Class 0: <strong>{probs.get('class_0')}</strong> | Class 1: <strong>{probs.get('class_1')}</strong></p>
                        <p><strong>Fused Representation ({fusion.get('embedding_dim')}D):</strong> <code>[{vec_sample}]</code></p>
                    </div>
                </div>
            </div>
            """
        else:
            fusion_html = "<div class='card'><p><em>Fusion Transformer not executed for this session.</em></p></div>"

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>NOVA Session Report — {session_id}</title>
    <style>
        :root {{
            --bg: #0d1117;
            --card-bg: #161b22;
            --border: #30363d;
            --text: #c9d1d9;
            --text-heading: #f0f6fc;
            --accent: #58a6ff;
            --success: #2ea043;
            --warning: #d29922;
            --purple: #bc8cff;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            background-color: var(--bg);
            color: var(--text);
            margin: 0;
            padding: 24px;
            line-height: 1.5;
        }}
        .container {{
            max-width: 1100px;
            margin: 0 auto;
        }}
        header {{
            border-bottom: 1px solid var(--border);
            padding-bottom: 16px;
            margin-bottom: 24px;
        }}
        h1, h2, h3 {{
            color: var(--text-heading);
            margin-top: 0;
        }}
        .meta-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
            gap: 16px;
            margin-bottom: 20px;
        }}
        .card {{
            background: var(--card-bg);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 16px;
            margin-bottom: 20px;
        }}
        .badge {{
            display: inline-block;
            padding: 2px 8px;
            border-radius: 12px;
            font-size: 12px;
            font-weight: 600;
        }}
        .badge.success {{ background: rgba(46, 160, 67, 0.2); color: #3fb950; }}
        .badge.topic {{ background: rgba(88, 166, 255, 0.2); color: #58a6ff; }}
        .badge.method {{ background: rgba(188, 140, 255, 0.2); color: #d2a8ff; }}
        .badge.expr {{ background: rgba(210, 153, 34, 0.2); color: #e3b341; }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 12px;
        }}
        th, td {{
            text-align: left;
            padding: 10px 12px;
            border-bottom: 1px solid var(--border);
            font-size: 14px;
        }}
        th {{
            background: rgba(255, 255, 255, 0.03);
            color: var(--text-heading);
        }}
        .turn-card {{
            background: rgba(255, 255, 255, 0.02);
            border: 1px solid var(--border);
            border-radius: 6px;
            padding: 12px;
            margin-bottom: 12px;
        }}
        .turn-header {{
            display: flex;
            justify-content: space-between;
            font-weight: bold;
            margin-bottom: 8px;
            font-size: 13px;
        }}
        code {{
            background: rgba(110, 118, 129, 0.2);
            padding: 2px 6px;
            border-radius: 4px;
            font-family: ui-monospace, SFMono-Regular, monospace;
            font-size: 13px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>NOVA Research Session Report</h1>
            <p><strong>Session ID:</strong> <code>{session_id}</code> | <strong>Participant ID:</strong> <code>{research_id}</code></p>
        </header>

        <div class="meta-grid">
            <div class="card">
                <h3>Session Summary</h3>
                <p><strong>Duration:</strong> {duration_sec:.1f} seconds</p>
                <p><strong>Total Turns:</strong> {total_turns}</p>
                <p><strong>Camera Ingestion:</strong> {c_valid}/{c_total} frames ({c_rate*100:.1f}%)</p>
                <p><strong>Created:</strong> {created_at}</p>
                <p><strong>Finalized:</strong> {ended_at}</p>
            </div>
            <div class="card">
                <h3>Audio Modality (64 Feats)</h3>
                <p><strong>Status:</strong> <span class="badge {'success' if audio_pred and audio_pred.get('available') else ''}">{audio_pred.get('status') if audio_pred else 'Not processed'}</span></p>
                <p><strong>Binary Risk Prediction:</strong> {audio_pred.get('prediction_binary') if audio_pred else 'N/A'}</p>
                <p><strong>Probability:</strong> {audio_pred.get('probability') if audio_pred else 'N/A'}</p>
            </div>
            <div class="card">
                <h3>Face Modality (35 Feats)</h3>
                <p><strong>Status:</strong> <span class="badge {'success' if face_pred and face_pred.get('available') else ''}">{face_pred.get('status') if face_pred else 'Not processed'}</span></p>
                <p><strong>Binary Risk Prediction:</strong> {face_pred.get('prediction_binary') if face_pred else 'N/A'}</p>
                <p><strong>Probability:</strong> {face_pred.get('probability') if face_pred else 'N/A'}</p>
            </div>
            <div class="card">
                <h3>Gaze Modality (16 Feats)</h3>
                <p><strong>Status:</strong> <span class="badge {'success' if gaze_pred and gaze_pred.get('available') else ''}">{gaze_pred.get('status') if gaze_pred else 'Not processed'}</span></p>
                <p><strong>Binary Risk Prediction:</strong> {gaze_pred.get('prediction_binary') if gaze_pred else 'N/A'}</p>
                <p><strong>Probability:</strong> {gaze_pred.get('probability') if gaze_pred else 'N/A'}</p>
            </div>
        </div>

        {fusion_html}

        <div class="card">
            <h3>Reinforcement Learning Adaptive Question Selection</h3>
            <table>
                <thead>
                    <tr>
                        <th>Turn</th>
                        <th>Question ID</th>
                        <th>Topic</th>
                        <th>Inquiry</th>
                        <th>Selection Method</th>
                        <th>Reward</th>
                        <th>Participant Response</th>
                    </tr>
                </thead>
                <tbody>
                    {rl_rows}
                </tbody>
            </table>
        </div>

        <div class="card">
            <h3>Dialogue Turns ({total_turns})</h3>
            {turns_html if turns_html else '<p>No dialogue turns recorded.</p>'}
        </div>

        <footer style="margin-top: 30px; text-align: center; color: #8b949e; font-size: 13px;">
            <p>NOVA Major Project — Behavioral Research Prototype. Involuntary behavioral biomarkers for research exploration. Not intended for clinical psychiatric diagnosis.</p>
        </footer>
    </div>
</body>
</html>
"""

    def _update_index_html(self):
        """Generates or updates index.html listing all finalized session reports."""
        sessions = []
        for s_dir in self.results_dir.glob("session_*"):
            if s_dir.is_dir() and (s_dir / "report.html").exists():
                s_json = s_dir / "session.json"
                meta = {}
                if s_json.exists():
                    try:
                        with open(s_json, "r", encoding="utf-8") as f:
                            meta = json.load(f)
                    except Exception:
                        pass
                sessions.append({
                    "id": s_dir.name,
                    "research_id": meta.get("research_id", "N/A"),
                    "turns": meta.get("total_turns", 0),
                    "duration": meta.get("duration_seconds", 0.0),
                    "created_at": meta.get("created_at", "")
                })

        rows = ""
        for s in sorted(sessions, key=lambda x: x["created_at"], reverse=True):
            rows += f"""
            <tr>
                <td><a href="{s['id']}/report.html" style="color:#58a6ff; font-weight:600;">{s['id']}</a></td>
                <td><code>{s['research_id']}</code></td>
                <td>{s['turns']}</td>
                <td>{s['duration']:.1f}s</td>
                <td>{s['created_at']}</td>
                <td><a href="{s['id']}/report.html" class="btn">View Report</a></td>
            </tr>
            """

        index_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>NOVA Research Sessions Index</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0d1117; color: #c9d1d9; padding: 30px; }}
        .container {{ max-width: 960px; margin: 0 auto; }}
        h1 {{ color: #f0f6fc; }}
        table {{ width: 100%; border-collapse: collapse; margin-top: 20px; }}
        th, td {{ padding: 12px; border-bottom: 1px solid #30363d; text-align: left; }}
        th {{ background: #161b22; color: #f0f6fc; }}
        .btn {{ display: inline-block; padding: 4px 10px; background: #238636; color: white; border-radius: 4px; text-decoration: none; font-size: 13px; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>NOVA Research Sessions Index</h1>
        <p>Repository of finalized multimodal research sessions.</p>
        <table>
            <thead>
                <tr>
                    <th>Session ID</th>
                    <th>Participant ID</th>
                    <th>Turns</th>
                    <th>Duration</th>
                    <th>Created</th>
                    <th>Action</th>
                </tr>
            </thead>
            <tbody>
                {rows if rows else '<tr><td colspan="6" style="text-align:center;">No sessions finalized yet.</td></tr>'}
            </tbody>
        </table>
    </div>
</body>
</html>
"""
        with open(self.results_dir / "index.html", "w", encoding="utf-8") as f:
            f.write(index_html)


report_generator_service = ReportGeneratorService()
