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
            phone_strong_vote_ratio=0.7,
            phone_weak_sec=5,
            phone_weak_vote_ratio=0.8,
            lying_sec=3,
            away_sec=3,
            sit_too_long_sec=10,
            vote_ratio=0.7,
            cooldown_sec=5,
            pomodoro_enabled=False,
        )
        defaults.update(kwargs)
        return BehaviorEngine(**defaults)

    def test_strong_phone_evidence_uses_fast_window(self) -> None:
        engine = self.make_engine(phone_sec=3, phone_weak_sec=6)
        outputs = [engine.update(obs(t, phone_strong=True)) for t in range(5)]
        self.assertEqual(["phone"], [e.behavior for o in outputs for e in o.events])

    def test_weak_phone_evidence_waits_for_slow_window(self) -> None:
        engine = self.make_engine(phone_sec=3, phone_weak_sec=5)
        early = [engine.update(obs(t, phone_weak=True)) for t in range(5)]
        self.assertFalse(any(output.events for output in early))
        late = engine.update(obs(5, phone_weak=True))
        self.assertEqual(["phone"], [event.behavior for event in late.events])

    def test_unassociated_desktop_phone_is_negative_evidence(self) -> None:
        engine = self.make_engine(phone_sec=2, phone_weak_sec=3)
        outputs = [engine.update(obs(t)) for t in range(8)]
        self.assertFalse(any(output.events for output in outputs))

    def test_strong_and_weak_windows_share_latch_and_cooldown(self) -> None:
        engine = self.make_engine(phone_sec=2, phone_weak_sec=3, cooldown_sec=20)
        outputs = [engine.update(obs(t, phone_strong=True)) for t in range(3)]
        outputs.extend(engine.update(obs(t, phone_weak=True)) for t in range(3, 9))
        self.assertEqual(1, sum(len(output.events) for output in outputs))

    def test_phone_progress_reports_window_coverage_votes_and_latch(self) -> None:
        engine = self.make_engine(phone_sec=2, phone_weak_sec=4, cooldown_sec=20)
        engine.update(obs(0, phone_strong=True))
        engine.update(obs(1, phone_weak=True))
        engine.update(obs(2, phone_strong=True))

        progress = engine.phone_progress

        self.assertEqual(2, progress.strong.elapsed_sec)
        self.assertEqual(2, progress.strong.duration_sec)
        self.assertAlmostEqual(2 / 3, progress.strong.vote_ratio)
        self.assertEqual(0.7, progress.strong.required_vote_ratio)
        self.assertEqual(2, progress.weak.elapsed_sec)
        self.assertEqual(4, progress.weak.duration_sec)
        self.assertEqual(1.0, progress.weak.vote_ratio)
        self.assertEqual(0.8, progress.weak.required_vote_ratio)
        self.assertFalse(progress.latched)

        engine.update(obs(3, phone_strong=True))
        engine.update(obs(4, phone_strong=True))
        self.assertTrue(engine.phone_progress.latched)

    def test_reset_phone_evidence_clears_reported_progress(self) -> None:
        engine = self.make_engine()
        engine.update(obs(0, phone_strong=True))
        engine.update(obs(1, phone_strong=True))
        engine.reset_phone_evidence()

        progress = engine.phone_progress

        self.assertEqual(0, progress.strong.elapsed_sec)
        self.assertEqual(0, progress.strong.vote_ratio)
        self.assertEqual(0, progress.weak.elapsed_sec)
        self.assertEqual(0, progress.weak.vote_ratio)
        self.assertFalse(progress.latched)

    def test_camera_merge_never_assembles_phone_evidence_across_views(self) -> None:
        merged = merge_observations(
            [obs(1, phone_near_hand=True), obs(1, head_down=True)], 1
        )
        self.assertFalse(merged.phone_strong)
        self.assertFalse(merged.phone_weak)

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

    def test_camera_outage_clears_both_phone_windows(self) -> None:
        engine = self.make_engine(phone_sec=2, phone_weak_sec=3, cooldown_sec=0)
        engine.update(obs(0, phone_strong=True))
        engine.update(obs(1, phone_strong=True))
        engine.mark_unavailable()
        after_restart = [
            engine.update(obs(t, phone_strong=True)) for t in (10, 11, 12)
        ]
        self.assertFalse(after_restart[0].events)
        self.assertFalse(after_restart[1].events)
        self.assertEqual(["phone"], [event.behavior for event in after_restart[2].events])

    def test_camera_topology_change_resets_only_phone_evidence(self) -> None:
        engine = self.make_engine(phone_sec=2, phone_weak_sec=3, cooldown_sec=0)
        engine.update(obs(0, phone_strong=True))
        engine.update(obs(1, phone_strong=True))
        engine.reset_phone_evidence()

        after_change = [
            engine.update(obs(t, phone_strong=True)) for t in (2, 3, 4)
        ]

        self.assertFalse(after_change[0].events)
        self.assertFalse(after_change[1].events)
        self.assertEqual(["phone"], [event.behavior for event in after_change[2].events])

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
