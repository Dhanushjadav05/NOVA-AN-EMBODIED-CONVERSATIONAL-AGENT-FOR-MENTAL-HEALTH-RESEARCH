import json
import logging
import random
import numpy as np
from typing import Dict, Any, Optional, List, Tuple

from app.config import settings

logger = logging.getLogger(__name__)

# 1. APPROVED RESEARCH QUESTION BANK (Reviewed, non-clinical, structured)
QUESTION_BANK = [
    {
        "id": "Q_WB_01",
        "topic": "T1_WELLBEING",
        "topic_name": "General Well-being & Mood",
        "text": "How have you been feeling overall lately?",
        "intent": "Baseline open inquiry into current subjective state."
    },
    {
        "id": "Q_WB_02",
        "topic": "T1_WELLBEING",
        "topic_name": "General Well-being & Mood",
        "text": "What parts of your day have felt most manageable or meaningful recently?",
        "intent": "Exploration of positive valence and functional capacity."
    },
    {
        "id": "Q_SL_01",
        "topic": "T2_SLEEP_FATIGUE",
        "topic_name": "Sleep & Energy",
        "text": "How has your sleep quality and energy level been recently?",
        "intent": "Investigation of sleep disruptions and psychomotor energy."
    },
    {
        "id": "Q_SL_02",
        "topic": "T2_SLEEP_FATIGUE",
        "topic_name": "Sleep & Energy",
        "text": "Do you feel rested when you wake up in the morning, or has fatigue been present?",
        "intent": "Assessment of morning restorative sleep vs chronic exhaustion."
    },
    {
        "id": "Q_RT_01",
        "topic": "T3_DAILY_ROUTINE",
        "topic_name": "Daily Routine & Work/Study",
        "text": "How has your daily routine or workload been feeling to keep up with?",
        "intent": "Exploration of routine consistency, task management, and executive load."
    },
    {
        "id": "Q_RT_02",
        "topic": "T3_DAILY_ROUTINE",
        "topic_name": "Daily Routine & Work/Study",
        "text": "Have you been able to focus on your usual activities without feeling overwhelmed?",
        "intent": "Inquiry into concentration and cognitive engagement."
    },
    {
        "id": "Q_SC_01",
        "topic": "T4_SOCIAL",
        "topic_name": "Social Connectedness",
        "text": "How connected have you felt to friends, family, or colleagues recently?",
        "intent": "Evaluation of social engagement and interpersonal belonging."
    },
    {
        "id": "Q_SC_02",
        "topic": "T4_SOCIAL",
        "topic_name": "Social Connectedness",
        "text": "Is there someone in your life you feel comfortable talking with when things get tough?",
        "intent": "Assessment of perceived social support availability."
    },
    {
        "id": "Q_ST_01",
        "topic": "T5_STRESS_COPING",
        "topic_name": "Stress & Coping Strategies",
        "text": "What kinds of challenges or stress have you noticed coming up lately?",
        "intent": "Identification of active stressors and emotional demands."
    },
    {
        "id": "Q_ST_02",
        "topic": "T5_STRESS_COPING",
        "topic_name": "Stress & Coping Strategies",
        "text": "What coping strategies, hobbies, or breaks have helped you unwind when feeling stressed?",
        "intent": "Exploration of adaptive coping mechanisms and resilience."
    }
]

QUESTION_MAP = {q["id"]: q for q in QUESTION_BANK}
ALL_TOPICS = ["T1_WELLBEING", "T2_SLEEP_FATIGUE", "T3_DAILY_ROUTINE", "T4_SOCIAL", "T5_STRESS_COPING"]


class SafetyLayer:
    """
    Validates that proposed questions strictly belong to the approved question bank
    and contain zero medical diagnoses, clinical assertions, or non-research content.
    """
    def validate_action(self, question_id: str) -> Tuple[bool, str, Dict[str, Any]]:
        if question_id not in QUESTION_MAP:
            return False, f"Question ID '{question_id}' not found in approved bank.", QUESTION_MAP["Q_WB_01"]
        
        q = QUESTION_MAP[question_id]
        
        # Guardrails against clinical claims
        forbidden_terms = ["diagnos", "ptsd", "major depression", "bipolar", "prescri", "disorder"]
        if any(term in q["text"].lower() for term in forbidden_terms):
            return False, "Question contains forbidden clinical diagnostic terms.", QUESTION_MAP["Q_WB_01"]
        
        return True, "Safety validation passed.", q


class RewardCalculator:
    """
    Configurable reward calculator implementing the research formula:
    Reward = InfoGain + TopicCoverage + Engagement - RepetitionPenalty - IrrelevancePenalty - SafetyPenalty
    """
    def __init__(
        self,
        w_topic: float = 2.0,
        w_info: float = 1.5,
        w_engage: float = 1.0,
        w_repeat: float = 3.0,
        w_irrel: float = 1.0,
        w_safety: float = 10.0
    ):
        self.w_topic = w_topic
        self.w_info = w_info
        self.w_engage = w_engage
        self.w_repeat = w_repeat
        self.w_irrel = w_irrel
        self.w_safety = w_safety

    def calculate_reward(
        self,
        question_id: str,
        topic: str,
        covered_topics_before: List[str],
        user_transcript: str,
        modality_count: int,
        safety_passed: bool,
        history_question_ids: List[str]
    ) -> Dict[str, Any]:
        
        # 1. Topic Coverage component: rewarded when opening a new topic
        is_new_topic = topic not in covered_topics_before
        topic_reward = self.w_topic if is_new_topic else 0.0

        # 2. Information Gain component: rewarded when user transcript is substantive and multimodal data available
        word_count = len(user_transcript.split()) if user_transcript else 0
        info_gain = min(word_count / 15.0, 1.0) * (1.0 + 0.25 * modality_count)
        info_reward = round(self.w_info * info_gain, 3)

        # 3. Engagement component: rewarded if participant spoke non-silence
        is_engaged = word_count >= 3 and "(silence)" not in user_transcript.lower()
        engage_reward = self.w_engage if is_engaged else 0.0

        # 4. Repetition Penalty: penalized if asking the exact same question or revisiting saturated topic
        repetition_count = history_question_ids.count(question_id)
        repetition_penalty = (repetition_count * self.w_repeat) if repetition_count > 0 else 0.0

        # 5. Irrelevance Penalty: minor penalty if repeating same topic consecutively without expanding
        last_q = history_question_ids[-1] if len(history_question_ids) > 0 else None
        last_topic = QUESTION_MAP[last_q]["topic"] if last_q and last_q in QUESTION_MAP else None
        irrel_penalty = self.w_irrel if (last_topic == topic and not is_new_topic) else 0.0

        # 6. Safety Penalty
        safety_penalty = 0.0 if safety_passed else self.w_safety

        total_reward = round(
            topic_reward + info_reward + engage_reward - repetition_penalty - irrel_penalty - safety_penalty,
            3
        )

        return {
            "total_reward": total_reward,
            "components": {
                "topic_coverage": topic_reward,
                "information_gain": info_reward,
                "engagement": engage_reward,
                "repetition_penalty": repetition_penalty,
                "irrelevance_penalty": irrel_penalty,
                "safety_penalty": safety_penalty
            }
        }


class FixedQuestionBaseline:
    """Fixed-order structured interview baseline."""
    ORDER = ["Q_WB_01", "Q_SL_01", "Q_RT_01", "Q_SC_01", "Q_ST_01", "Q_WB_02", "Q_SL_02", "Q_RT_02", "Q_SC_02", "Q_ST_02"]

    def select_question(self, turn_number: int, history_question_ids: List[str]) -> Dict[str, Any]:
        idx = (turn_number - 1) % len(self.ORDER)
        q_id = self.ORDER[idx]
        return {
            "question_id": q_id,
            "selection_method": "fixed_baseline",
            "question": QUESTION_MAP[q_id],
            "reason": f"Fixed sequential order turn #{turn_number}"
        }


class RLQuestionService:
    """
    Adaptive Reinforcement Learning Question Selection Policy.
    Uses Q-table / contextual representation to prioritize uncovered topics and informative dialogue trajectories.
    """
    def __init__(self):
        self.safety = SafetyLayer()
        self.reward_calc = RewardCalculator()
        self.fixed_baseline = FixedQuestionBaseline()

        self.policy_path = settings.DATA_DIR / "models" / "nova_rl_policy.json"
        self.q_table: Dict[str, Dict[str, float]] = {}
        self.is_trained: bool = False
        self.epsilon: float = 0.1  # Exploration rate during simulation

        self._load_policy()

    @property
    def is_loaded(self) -> bool:
        return self.is_trained or bool(self.q_table) or self.policy_path.exists()

    @property
    def question_bank(self):
        return QUESTION_BANK

    def get_all_questions(self) -> List[Dict[str, Any]]:
        return list(QUESTION_BANK)

    def _load_policy(self):
        if self.policy_path.exists():
            try:
                with open(self.policy_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.q_table = data.get("q_table", {})
                    self.is_trained = data.get("is_trained", True)
                logger.info(f"[RL_POLICY] Loaded trained RL policy ({len(self.q_table)} states).")
            except Exception as e:
                logger.warning(f"[RL_POLICY] Error loading policy from {self.policy_path}: {e}")
                self.is_trained = False
        else:
            logger.info("[RL_POLICY] No pre-trained policy checkpoint found. Running adaptive heuristic baseline.")
            self.is_trained = False

    def get_state_key(self, covered_topics: List[str], turn_number: int) -> str:
        """Constructs discrete state representation string."""
        cov_str = "-".join(sorted(list(set(covered_topics))))
        return f"turn_{turn_number}_topics_{cov_str or 'none'}"

    def select_next_question(
        self,
        turn_number: int,
        covered_topics: List[str],
        history_question_ids: List[str],
        fused_embedding: Optional[List[float]] = None,
        use_fixed_baseline: bool = False
    ) -> Dict[str, Any]:
        """
        Selects the next question using RL policy (or fixed baseline).
        """
        if use_fixed_baseline:
            return self.fixed_baseline.select_question(turn_number, history_question_ids)

        state_key = self.get_state_key(covered_topics, turn_number)
        uncovered_topics = [t for t in ALL_TOPICS if t not in covered_topics]

        # 1. If trained Q-table has values for state, pick argmax
        if self.is_trained and state_key in self.q_table and len(self.q_table[state_key]) > 0:
            actions = self.q_table[state_key]
            # Filter out recently asked questions to avoid direct repetition
            valid_actions = {a: q for a, q in actions.items() if history_question_ids.count(a) == 0}
            if valid_actions:
                best_q_id = max(valid_actions, key=valid_actions.get)
                valid, msg, q = self.safety.validate_action(best_q_id)
                return {
                    "question_id": q["id"],
                    "selection_method": "trained_rl",
                    "question": q,
                    "reason": f"Max Q-value ({actions[best_q_id]:.2f}) for state {state_key}",
                    "safety_validation": msg
                }

        # 2. Adaptive Rule-Based Policy: Prioritize uncovered topic questions
        candidate_questions = []
        if uncovered_topics:
            target_topic = uncovered_topics[0]
            candidate_questions = [q for q in QUESTION_BANK if q["topic"] == target_topic and q["id"] not in history_question_ids]

        if not candidate_questions:
            # Saturated: pick least recently asked question
            candidate_questions = [q for q in QUESTION_BANK if q["id"] not in history_question_ids[-3:]]

        chosen = random.choice(candidate_questions) if candidate_questions else QUESTION_BANK[0]
        valid, msg, q = self.safety.validate_action(chosen["id"])

        return {
            "question_id": q["id"],
            "selection_method": "adaptive_heuristic" if not self.is_trained else "trained_rl",
            "question": q,
            "reason": f"Topic coverage optimization targeting '{q['topic_name']}'",
            "safety_validation": msg
        }

    def train_simulation(self, num_episodes: int = 500, max_turns: int = 5) -> Dict[str, Any]:
        """
        Trains the tabular RL Q-learning policy in a simulated interview environment.
        """
        alpha = 0.1
        gamma = 0.9
        epsilon = 0.2
        actions = [q["id"] for q in QUESTION_BANK]

        self.q_table = {}
        total_rewards = []

        for ep in range(num_episodes):
            covered_topics = []
            history_q_ids = []
            ep_reward = 0.0

            for turn in range(1, max_turns + 1):
                state_key = self.get_state_key(covered_topics, turn)
                if state_key not in self.q_table:
                    self.q_table[state_key] = {a: 0.0 for a in actions}

                # Epsilon-greedy action selection
                if random.random() < epsilon:
                    a = random.choice(actions)
                else:
                    a = max(self.q_table[state_key], key=self.q_table[state_key].get)

                # Simulated environment step
                q_obj = QUESTION_MAP[a]
                topic = q_obj["topic"]
                cov_before = list(covered_topics)

                # Simulated user response
                sim_words = random.randint(8, 30)
                sim_transcript = " ".join(["word"] * sim_words)
                safety_ok, _, _ = self.safety.validate_action(a)

                # Calculate reward
                rew_dict = self.reward_calc.calculate_reward(
                    question_id=a,
                    topic=topic,
                    covered_topics_before=cov_before,
                    user_transcript=sim_transcript,
                    modality_count=3,
                    safety_passed=safety_ok,
                    history_question_ids=history_q_ids
                )
                r = rew_dict["total_reward"]
                ep_reward += r

                # State transition
                if topic not in covered_topics:
                    covered_topics.append(topic)
                history_q_ids.append(a)

                next_state_key = self.get_state_key(covered_topics, turn + 1)
                if next_state_key not in self.q_table:
                    self.q_table[next_state_key] = {act: 0.0 for act in actions}

                # Q-learning Bellman update
                max_next_q = max(self.q_table[next_state_key].values())
                self.q_table[state_key][a] += alpha * (r + gamma * max_next_q - self.q_table[state_key][a])

            total_rewards.append(ep_reward)

        self.is_trained = True
        avg_reward = float(np.mean(total_rewards[-50:]))

        # Save checkpoint
        self.policy_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.policy_path, "w", encoding="utf-8") as f:
            json.dump({
                "is_trained": True,
                "episodes": num_episodes,
                "avg_reward_last_50": round(avg_reward, 3),
                "q_table": self.q_table
            }, f, indent=2)

        logger.info(f"[RL_POLICY] Trained Q-table across {num_episodes} episodes. Avg final reward: {avg_reward:.2f}")
        return {
            "status": "trained",
            "episodes": num_episodes,
            "states_learned": len(self.q_table),
            "avg_reward": round(avg_reward, 3)
        }

rl_question_service = RLQuestionService()
