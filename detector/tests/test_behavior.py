import unittest
from dataclasses import fields

from congyin_detector.behavior import BehaviorEngine, Observation, merge_observations


def obs(t: float, **kwargs: object) -> Observation:
    defaults = {"person_present": True, "confidence": 0.9}
    defaults.update(kwargs)
    return Observation(timestamp=t, **defaults)


class BehaviorEngineTests(unittest.TestCase):
    def make_engine(self, **kwargs: object) -> BehaviorEngine:
        defaults = dict(
            enabled=["phone", "lying", "away", "sit_too_long"],
            phone_overlap_sec=2,
            phone_overlap_vote_ratio=0.8,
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

    def test_phone_overlap_uses_fast_vote_window(self) -> None:
        engine = self.make_engine(phone_overlap_sec=2, cooldown_sec=0)

        outputs = [
            engine.update(obs(t, phone_body_overlap=hit))
            for t, hit in zip(
                (0, 0.5, 1, 1.5, 2),
                (True, True, False, True, True),
            )
        ]
        events = [event for output in outputs for event in output.events]

        self.assertEqual(["phone"], [event.behavior for event in events])
        self.assertEqual(2, events[0].duration_sec)

    def test_phone_candidates_use_overlap_then_strong_then_weak_priority(self) -> None:
        overlap_engine = self.make_engine(
            phone_overlap_sec=2,
            phone_sec=2,
            phone_weak_sec=2,
            cooldown_sec=0,
        )
        strong_engine = self.make_engine(
            phone_overlap_sec=2,
            phone_sec=2,
            phone_weak_sec=2,
            cooldown_sec=0,
        )
        overlap_events = []
        strong_events = []
        for t, confidence, primary_hit in zip(
            (0, 0.5, 1, 1.5, 2),
            (0.1, 0.1, 0.9, 0.1, 0.1),
            (True, True, False, True, True),
        ):
            overlap_events.extend(
                overlap_engine.update(
                    obs(
                        t,
                        confidence=confidence,
                        phone_body_overlap=primary_hit,
                        phone_strong=True,
                        phone_weak=True,
                    )
                ).events
            )
            strong_events.extend(
                strong_engine.update(
                    obs(
                        t,
                        confidence=confidence,
                        phone_strong=primary_hit,
                        phone_weak=True,
                    )
                ).events
            )

        self.assertEqual(0.1, overlap_events[0].confidence)
        self.assertEqual(0.1, strong_events[0].confidence)

    def test_merged_phone_priority_keeps_overlap_camera_confidence(self) -> None:
        engine = self.make_engine(
            phone_overlap_sec=2,
            phone_overlap_vote_ratio=1,
            phone_sec=2,
            phone_strong_vote_ratio=1,
            phone_weak_sec=2,
            phone_weak_vote_ratio=1,
            cooldown_sec=0,
        )
        events = []
        for t in (0, 0.5, 1, 1.5, 2):
            merged = merge_observations(
                [
                    obs(t, phone_body_overlap=True, confidence=0.2),
                    obs(t, phone_strong=True, confidence=0.99),
                ],
                t,
            )
            events.extend(engine.update(merged).events)

        self.assertEqual(["phone"], [event.behavior for event in events])
        self.assertEqual(0.2, events[0].confidence)

    def test_merged_phone_and_lying_keep_independent_confidences(self) -> None:
        engine = self.make_engine(
            phone_overlap_sec=2,
            phone_overlap_vote_ratio=1,
            lying_sec=2,
            vote_ratio=1,
            cooldown_sec=0,
        )
        events = []
        for t in (0, 0.5, 1, 1.5, 2):
            merged = merge_observations(
                [
                    obs(t, phone_body_overlap=True, confidence=0.2),
                    obs(t, lying_pose=True, confidence=0.99),
                ],
                t,
            )
            events.extend(engine.update(merged).events)

        confidences = {event.behavior: event.confidence for event in events}
        self.assertEqual(0.2, confidences["phone"])
        self.assertEqual(0.99, confidences["lying"])

    def test_zero_channel_confidence_does_not_fall_back_to_aggregate(self) -> None:
        engine = self.make_engine(
            phone_overlap_sec=1,
            phone_overlap_vote_ratio=1,
            cooldown_sec=0,
        )
        events = []
        for t in (0, 0.5, 1):
            events.extend(
                engine.update(
                    obs(
                        t,
                        phone_body_overlap=True,
                        phone_overlap_confidence=0.0,
                    )
                ).events
            )

        self.assertEqual(0.0, events[0].confidence)

    def test_weak_window_uses_maximum_active_source_confidence(self) -> None:
        engine = self.make_engine(
            phone_sec=10,
            phone_weak_sec=1,
            phone_weak_vote_ratio=1,
            cooldown_sec=0,
        )
        events = []
        for t in (0, 0.5, 1):
            events.extend(
                engine.update(
                    obs(
                        t,
                        phone_weak=True,
                        phone_strong_confidence=0.99,
                        phone_weak_confidence=0.2,
                    )
                ).events
            )

        self.assertEqual(0.2, events[0].confidence)

        both_active_engine = self.make_engine(
            phone_sec=10,
            phone_weak_sec=1,
            phone_weak_vote_ratio=1,
            cooldown_sec=0,
        )
        both_active_events = []
        for t in (0, 0.5, 1):
            both_active_events.extend(
                both_active_engine.update(
                    obs(
                        t,
                        phone_strong=True,
                        phone_weak=True,
                        phone_strong_confidence=0.2,
                        phone_weak_confidence=0.8,
                    )
                ).events
            )

        self.assertEqual(0.8, both_active_events[0].confidence)

    def test_observation_channel_confidences_follow_all_legacy_fields(self) -> None:
        self.assertEqual(
            [
                "phone_body_overlap",
                "phone_overlap_confidence",
                "phone_strong_confidence",
                "phone_weak_confidence",
                "lying_confidence",
            ],
            [field.name for field in fields(Observation)][-5:],
        )

    def test_phone_window_requires_positive_current_sample(self) -> None:
        engine = self.make_engine(
            phone_overlap_sec=2,
            phone_overlap_vote_ratio=0.8,
            cooldown_sec=0,
        )
        outputs = [
            engine.update(obs(t, phone_body_overlap=True))
            for t in (0, 0.5, 1, 1.5)
        ]
        outputs.append(engine.update(obs(2, phone_body_overlap=False)))

        self.assertFalse(any(output.events for output in outputs))

    def test_phone_window_preserves_sample_before_exact_cutoff(self) -> None:
        engine = self.make_engine(
            phone_overlap_sec=2,
            phone_overlap_vote_ratio=1,
            cooldown_sec=0,
        )

        outputs = [
            engine.update(obs(t, phone_body_overlap=True)) for t in (0, 1.1, 2.1)
        ]

        self.assertEqual(
            ["phone"], [event.behavior for output in outputs for event in output.events]
        )

    def test_sparse_phone_overlap_restarts_its_fast_window(self) -> None:
        engine = self.make_engine(
            phone_overlap_sec=2,
            phone_overlap_vote_ratio=1,
            cooldown_sec=0,
        )

        first = engine.update(obs(0, phone_body_overlap=True))
        sparse = engine.update(obs(4.9, phone_body_overlap=True))

        self.assertFalse(first.events)
        self.assertFalse(sparse.events)
        self.assertEqual(0, engine.phone_progress.overlap.elapsed_sec)
        self.assertEqual(1, engine.phone_progress.overlap.vote_ratio)

    def test_continuing_phone_overlap_emits_once_while_latched(self) -> None:
        engine = self.make_engine(phone_overlap_sec=2, cooldown_sec=0)

        outputs = [
            engine.update(obs(index * 0.5, phone_body_overlap=True))
            for index in range(15)
        ]

        self.assertEqual(1, sum(len(output.events) for output in outputs))

    def test_three_phone_negatives_unlatch_but_cooldown_blocks_strong_window(self) -> None:
        engine = self.make_engine(phone_overlap_sec=2, cooldown_sec=60)
        initial = [
            engine.update(obs(index * 0.5, phone_body_overlap=True))
            for index in range(5)
        ]
        negatives = [engine.update(obs(t)) for t in (2.5, 3, 3.5)]

        cleared = engine.phone_progress
        self.assertEqual(0, cleared.overlap.elapsed_sec)
        self.assertEqual(0, cleared.strong.elapsed_sec)
        self.assertEqual(0, cleared.weak.elapsed_sec)
        self.assertFalse(cleared.latched)

        strong = [
            engine.update(obs(t, phone_strong=True))
            for t in (4, 4.5, 5, 5.5, 6)
        ]

        self.assertEqual(1, sum(len(output.events) for output in initial))
        self.assertFalse(any(output.events for output in negatives))
        self.assertFalse(any(output.events for output in strong))
        self.assertFalse(engine.phone_progress.latched)
        self.assertEqual(2, engine.phone_progress.strong.elapsed_sec)
        self.assertEqual(1.0, engine.phone_progress.strong.vote_ratio)

    def test_fresh_overlap_after_three_negatives_and_cooldown_emits_again(self) -> None:
        engine = self.make_engine(phone_overlap_sec=2, cooldown_sec=1)
        outputs = [
            engine.update(obs(index * 0.5, phone_body_overlap=True))
            for index in range(5)
        ]
        outputs.extend(engine.update(obs(t)) for t in (2.5, 3, 3.5))
        outputs.extend(
            engine.update(obs(t, phone_body_overlap=True))
            for t in (4, 4.5, 5, 5.5, 6)
        )

        self.assertEqual(2, sum(len(output.events) for output in outputs))

    def test_phone_overlap_progress_and_outage_reset(self) -> None:
        engine = self.make_engine(phone_overlap_sec=2, phone_overlap_vote_ratio=0.8)
        engine.update(obs(0, phone_body_overlap=True))
        engine.update(obs(0.5))
        engine.update(obs(1, phone_body_overlap=True))

        progress = engine.phone_progress.overlap
        self.assertEqual(1, progress.elapsed_sec)
        self.assertEqual(2, progress.duration_sec)
        self.assertAlmostEqual(2 / 3, progress.vote_ratio)
        self.assertEqual(0.8, progress.required_vote_ratio)

        engine.mark_unavailable()

        progress = engine.phone_progress.overlap
        self.assertEqual(0, progress.elapsed_sec)
        self.assertEqual(0, progress.vote_ratio)

    def test_phone_progress_exposes_overlap_before_fallback_windows(self) -> None:
        progress = self.make_engine().phone_progress

        self.assertEqual(
            ["overlap", "strong", "weak", "latched"],
            [field.name for field in fields(progress)],
        )

    def test_phone_overlap_is_person_gated_and_pauses_focus_time(self) -> None:
        absent_engine = self.make_engine(enabled=["phone"], cooldown_sec=0)
        absent = [
            absent_engine.update(
                obs(t, person_present=False, phone_body_overlap=True)
            )
            for t in (0, 0.5, 1, 1.5, 2)
        ]
        self.assertFalse(any(output.events for output in absent))

        focus_engine = self.make_engine(
            enabled=["phone", "sit_too_long"], sit_too_long_sec=2, cooldown_sec=0
        )
        focus_outputs = [focus_engine.update(obs(0))]
        focus_outputs.extend(
            focus_engine.update(obs(t, phone_body_overlap=True))
            for t in (1, 2, 3)
        )
        focus_outputs.extend(focus_engine.update(obs(t)) for t in (4, 5))

        self.assertFalse(
            any(
                event.behavior == "sit_too_long"
                for output in focus_outputs
                for event in output.events
            )
        )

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

        self.assertEqual(0, progress.overlap.elapsed_sec)
        self.assertEqual(0, progress.overlap.vote_ratio)
        self.assertEqual(0, progress.strong.elapsed_sec)
        self.assertEqual(0, progress.strong.vote_ratio)
        self.assertEqual(0, progress.weak.elapsed_sec)
        self.assertEqual(0, progress.weak.vote_ratio)
        self.assertFalse(progress.latched)

    def test_camera_merge_never_assembles_phone_evidence_across_views(self) -> None:
        merged = merge_observations(
            [
                obs(1, phone_near_hand=True, phone_body_overlap=False),
                obs(1, head_down=True, phone_body_overlap=False),
            ],
            1,
        )
        self.assertFalse(merged.phone_strong)
        self.assertFalse(merged.phone_weak)
        self.assertFalse(merged.phone_body_overlap)

        already_matched = merge_observations(
            [
                obs(
                    2,
                    person_present=False,
                    phone_body_overlap=True,
                    confidence=0.7,
                ),
                obs(
                    2,
                    person_present=False,
                    phone_body_overlap=False,
                    confidence=0.2,
                ),
            ],
            2,
        )
        self.assertTrue(already_matched.phone_body_overlap)
        self.assertEqual(0.7, already_matched.confidence)

    def test_camera_merge_preserves_aggregate_confidence(self) -> None:
        merged = merge_observations(
            [
                obs(3, phone_body_overlap=True, confidence=0.2),
                obs(3, confidence=0.99),
            ],
            3,
        )

        self.assertTrue(merged.phone_body_overlap)
        self.assertEqual(0.99, merged.confidence)

    def test_camera_merge_preserves_explicit_zero_channel_confidence(self) -> None:
        merged = merge_observations(
            [
                obs(
                    4,
                    phone_body_overlap=True,
                    confidence=0.9,
                    phone_overlap_confidence=0.0,
                )
            ],
            4,
        )

        self.assertEqual(0.9, merged.confidence)
        self.assertEqual(0.0, merged.phone_overlap_confidence)

    def test_camera_remerge_preserves_prior_channel_confidence(self) -> None:
        first = merge_observations(
            [
                obs(5, phone_body_overlap=True, confidence=0.2),
                obs(5, confidence=0.99),
            ],
            5,
        )
        second = merge_observations(
            [first, obs(5, confidence=0.95)],
            5,
        )

        self.assertEqual(0.2, first.phone_overlap_confidence)
        self.assertEqual(0.99, first.confidence)
        self.assertEqual(0.2, second.phone_overlap_confidence)
        self.assertEqual(0.99, second.confidence)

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

    def test_phone_gap_and_backward_clock_reset_windows_but_preserve_cooldown(self) -> None:
        engine = self.make_engine(phone_overlap_sec=2, cooldown_sec=60)
        initial = [
            engine.update(obs(t, phone_body_overlap=True))
            for t in (0, 0.5, 1, 1.5, 2)
        ]
        self.assertEqual(1, sum(len(output.events) for output in initial))

        after_gap = engine.update(obs(8, phone_body_overlap=True))
        self.assertEqual(0, engine.phone_progress.overlap.elapsed_sec)
        gap_window = [
            engine.update(obs(t, phone_body_overlap=True)) for t in (8.5, 9, 10)
        ]

        after_backward_clock = engine.update(obs(4, phone_body_overlap=True))
        self.assertEqual(0, engine.phone_progress.overlap.elapsed_sec)
        backward_window = [
            engine.update(obs(t, phone_body_overlap=True)) for t in (4.5, 5, 6)
        ]

        self.assertFalse(after_gap.events)
        self.assertFalse(any(output.events for output in gap_window))
        self.assertFalse(after_backward_clock.events)
        self.assertFalse(any(output.events for output in backward_window))

    def test_camera_outage_clears_all_phone_windows(self) -> None:
        engine = self.make_engine(phone_sec=2, phone_weak_sec=3, cooldown_sec=0)
        engine.update(obs(0, phone_body_overlap=True))
        engine.update(obs(1, phone_body_overlap=True))
        engine.mark_unavailable()
        self.assertEqual(0, engine.phone_progress.overlap.elapsed_sec)
        after_restart = [
            engine.update(obs(t, phone_body_overlap=True)) for t in (10, 11, 12)
        ]
        self.assertFalse(after_restart[0].events)
        self.assertFalse(after_restart[1].events)
        self.assertEqual(["phone"], [event.behavior for event in after_restart[2].events])

    def test_camera_topology_change_resets_only_phone_evidence(self) -> None:
        engine = self.make_engine(phone_sec=2, phone_weak_sec=3, cooldown_sec=0)
        engine.update(obs(0, phone_body_overlap=True))
        engine.update(obs(1, phone_body_overlap=True))
        engine.reset_phone_evidence()
        self.assertEqual(0, engine.phone_progress.overlap.elapsed_sec)

        after_change = [
            engine.update(obs(t, phone_body_overlap=True)) for t in (2, 3, 4)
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

    def test_live_phone_thresholds_clear_samples_and_preserve_cooldown(self) -> None:
        engine = self.make_engine(phone_overlap_sec=2, cooldown_sec=60)
        initial = [
            engine.update(obs(index * 0.5, phone_body_overlap=True))
            for index in range(5)
        ]
        self.assertEqual(1, sum(len(output.events) for output in initial))

        applied = engine.apply_thresholds(
            {"phone_overlap_sec": 1, "phone_sec": 2, "phone_weak_sec": 4}
        )

        self.assertEqual(
            {"phone_overlap_sec": 1.0, "phone_sec": 2.0, "phone_weak_sec": 4.0},
            applied,
        )
        progress = engine.phone_progress
        self.assertEqual(1, progress.overlap.duration_sec)
        self.assertEqual(2, progress.strong.duration_sec)
        self.assertEqual(4, progress.weak.duration_sec)
        self.assertEqual(0, progress.overlap.elapsed_sec)
        self.assertEqual(0, progress.strong.elapsed_sec)
        self.assertEqual(0, progress.weak.elapsed_sec)
        self.assertFalse(progress.latched)

        during_cooldown = [
            engine.update(obs(t, phone_body_overlap=True)) for t in (2.5, 3, 3.5)
        ]
        self.assertFalse(any(output.events for output in during_cooldown))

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
