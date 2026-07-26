import unittest

from congyin_detector.behavior import BehaviorEngine, Observation, merge_observations


def obs(t: float, **kwargs: object) -> Observation:
    defaults = {"person_present": True, "confidence": 0.9}
    defaults.update(kwargs)
    return Observation(timestamp=t, **defaults)


class BehaviorEngineTests(unittest.TestCase):
    def make_engine(self, **kwargs: object) -> BehaviorEngine:
        defaults = dict(
            enabled=["phone", "lying", "away", "sit_too_long"],
            phone_sec=3,
            lying_sec=3,
            away_sec=3,
            sit_too_long_sec=10,
            vote_ratio=0.7,
            cooldown_sec=5,
            pomodoro_enabled=False,
        )
        defaults.update(kwargs)
        return BehaviorEngine(**defaults)

    def test_phone_requires_phone_hand_and_head(self) -> None:
        engine = self.make_engine()
        emitted = []
        for t in range(6):
            emitted.extend(engine.update(obs(t, phone_near_hand=True, head_down=False)).events)
        self.assertEqual([], emitted)

    def test_phone_uses_temporal_vote_and_latches(self) -> None:
        engine = self.make_engine()
        emitted = []
        for t, hit in enumerate([True, True, False, True, True, True, True, True]):
            emitted.extend(
                engine.update(obs(t, phone_near_hand=hit, head_down=hit)).events
            )
        self.assertEqual(1, len(emitted))
        self.assertEqual("phone", emitted[0].behavior)

    def test_temporal_vote_handles_non_divisible_sample_interval(self) -> None:
        engine = self.make_engine(phone_sec=10)
        emitted = []
        for index in range(200):
            emitted.extend(
                engine.update(
                    obs(index * 0.3, phone_near_hand=True, head_down=True)
                ).events
            )
        self.assertEqual(["phone"], [event.behavior for event in emitted])

    def test_sampling_gap_does_not_count_as_behavior_duration(self) -> None:
        engine = self.make_engine(phone_sec=10)
        engine.update(obs(0, phone_near_hand=True, head_down=True))
        output = engine.update(obs(100, phone_near_hand=True, head_down=True))
        self.assertFalse(output.events)

    def test_camera_outage_does_not_count_as_away_time(self) -> None:
        engine = self.make_engine(sit_too_long_sec=4)
        for t in range(4):
            engine.update(obs(t))
        engine.update(obs(4, person_present=False))

        engine.mark_unavailable()
        engine.update(obs(100, person_present=False))
        engine.update(obs(101))
        output = engine.update(obs(102))

        self.assertEqual(["sit_too_long"], [event.behavior for event in output.events])

    def test_multiple_cameras_are_merged_without_cross_camera_phone_match(self) -> None:
        merged = merge_observations(
            [
                obs(1, phone_near_hand=True, head_down=False),
                obs(1, phone_near_hand=False, head_down=True, confidence=0.8),
            ],
            1,
        )
        self.assertTrue(merged.person_present)
        self.assertFalse(merged.phone_near_hand)

        matched = merge_observations(
            [obs(2), obs(2, phone_near_hand=True, head_down=True, confidence=0.7)],
            2,
        )
        self.assertTrue(matched.phone_near_hand)
        self.assertTrue(matched.head_down)

    def test_away_behavior(self) -> None:
        engine = self.make_engine()
        events = []
        for t in range(5):
            events.extend(engine.update(obs(t, person_present=False)).events)
        self.assertEqual(["away"], [event.behavior for event in events])

    def test_rest_phase_suppresses_slacking(self) -> None:
        engine = self.make_engine(
            pomodoro_enabled=True, focus_sec=2, rest_sec=10, pause_during_rest=True
        )
        outputs = [engine.update(obs(t)) for t in range(3)]
        outputs.extend(
            engine.update(obs(t, phone_near_hand=True, head_down=True))
            for t in range(3, 8)
        )
        self.assertEqual("rest", outputs[-1].state)
        events = [event for output in outputs for event in output.events]
        self.assertEqual(["sit_too_long"], [event.behavior for event in events])

    def test_sit_too_long(self) -> None:
        engine = self.make_engine()
        outputs = [engine.update(obs(t)) for t in range(11)]
        output = outputs[-1]
        self.assertEqual("sit_too_long", output.events[0].behavior)
        self.assertEqual("wellness_reminder", output.events[0].event)

    def test_away_time_does_not_count_toward_sitting(self) -> None:
        engine = self.make_engine(
            away_sec=3, sit_too_long_sec=4, pomodoro_enabled=True, focus_sec=4
        )
        outputs = [engine.update(obs(t, person_present=False)) for t in range(10)]
        self.assertEqual("focus", outputs[-1].state)
        self.assertFalse(
            any(
                event.behavior == "sit_too_long"
                for output in outputs
                for event in output.events
            )
        )

    def test_slacking_pauses_focus_accumulation(self) -> None:
        engine = self.make_engine(
            sit_too_long_sec=4, pomodoro_enabled=True, focus_sec=4
        )
        outputs = [engine.update(obs(t)) for t in range(3)]
        outputs.extend(
            engine.update(obs(t, phone_near_hand=True, head_down=True))
            for t in range(3, 8)
        )
        self.assertEqual("focus", outputs[-1].state)
        self.assertFalse(any(event.behavior == "sit_too_long" for output in outputs for event in output.events))

    def test_live_threshold_update_and_mute(self) -> None:
        engine = self.make_engine()
        self.assertEqual({"phone_sec": 1.0}, engine.apply_thresholds({"phone_sec": 1}))
        engine.mute(0, 1)
        outputs = [
            engine.update(obs(t, phone_near_hand=True, head_down=True)) for t in range(4)
        ]
        self.assertFalse(any(output.events for output in outputs))

    def test_mute_expiry_requires_a_fresh_full_window(self) -> None:
        engine = self.make_engine()
        engine.mute(0, 0.05)  # 三秒
        before = [
            engine.update(obs(t, phone_near_hand=True, head_down=True)) for t in range(6)
        ]
        self.assertFalse(any(output.events for output in before))
        after = engine.update(obs(6, phone_near_hand=True, head_down=True))
        self.assertEqual(["phone"], [event.behavior for event in after.events])


if __name__ == "__main__":
    unittest.main()
