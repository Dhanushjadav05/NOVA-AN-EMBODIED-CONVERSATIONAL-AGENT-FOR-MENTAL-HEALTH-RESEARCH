import sys
from pathlib import Path

backend_dir = Path(__file__).resolve().parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from app.services.rl_question_service import (
    QUESTION_BANK,
    SafetyLayer,
    RewardCalculator,
    FixedQuestionBaseline,
    rl_question_service
)

def test_safety_layer():
    print("=== Testing Safety Layer ===")
    safety = SafetyLayer()
    
    # Valid question
    valid, msg, q = safety.validate_action("Q_WB_01")
    assert valid is True, f"Expected valid question: {msg}"
    assert q["id"] == "Q_WB_01"
    print("Valid question verification: PASS")

    # Invalid question ID
    valid_inv, msg_inv, fallback_q = safety.validate_action("INVALID_999")
    assert valid_inv is False, "Expected invalid question ID to fail"
    assert fallback_q["id"] == "Q_WB_01"
    print("Invalid question ID rejection & fallback: PASS")

def test_reward_calculator():
    print("\n=== Testing Reward Calculator ===")
    calc = RewardCalculator()

    # Case 1: First turn opening a new topic with substantive answer
    res1 = calc.calculate_reward(
        question_id="Q_WB_01",
        topic="T1_WELLBEING",
        covered_topics_before=[],
        user_transcript="I have been doing well, thank you for asking.",
        modality_count=3,
        safety_passed=True,
        history_question_ids=[]
    )
    print("Reward Case 1 (New Topic + Answer):", res1)
    assert res1["total_reward"] > 0
    assert res1["components"]["topic_coverage"] == 2.0
    assert res1["components"]["repetition_penalty"] == 0.0

    # Case 2: Repeating same question
    res2 = calc.calculate_reward(
        question_id="Q_WB_01",
        topic="T1_WELLBEING",
        covered_topics_before=["T1_WELLBEING"],
        user_transcript="Same thing.",
        modality_count=3,
        safety_passed=True,
        history_question_ids=["Q_WB_01"]
    )
    print("Reward Case 2 (Repeated Question Penalty):", res2)
    assert res2["components"]["repetition_penalty"] > 0

def test_rl_training_and_selection():
    print("\n=== Testing RL Training Simulation & Selection ===")
    train_res = rl_question_service.train_simulation(num_episodes=100, max_turns=5)
    print("Training result:", train_res)
    assert train_res["status"] == "trained"
    assert train_res["states_learned"] > 0

    # Action selection
    q_sel = rl_question_service.select_next_question(
        turn_number=1,
        covered_topics=[],
        history_question_ids=[]
    )
    print("RL Selected Question:", q_sel)
    assert q_sel["question_id"] in [q["id"] for q in QUESTION_BANK]
    assert "question" in q_sel
    assert len(q_sel["question"]["text"]) > 0

def test_fixed_baseline():
    print("\n=== Testing Fixed Question Baseline ===")
    baseline = FixedQuestionBaseline()
    q1 = baseline.select_question(1, [])
    q2 = baseline.select_question(2, [q1["question_id"]])
    assert q1["question_id"] == "Q_WB_01"
    assert q2["question_id"] == "Q_SL_01"
    print("Fixed Baseline 2-turn sequence: PASS")

if __name__ == "__main__":
    test_safety_layer()
    test_reward_calculator()
    test_rl_training_and_selection()
    test_fixed_baseline()
    print("\n>>> ALL RL POLICY AND SAFETY TESTS PASSED SUCCESSFULLY! <<<")
