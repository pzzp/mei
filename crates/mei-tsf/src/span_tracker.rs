//! Unified UTF-16 ACP span tracker for `ITfTextEditSink::OnEndEdit` and `ITfKeyEventSink`.
//!
//! Tracks the contiguous document tail `[start_acp, end_acp)` corresponding to the server
//! session's rolling `neural_context` across composed commits, Chinese punctuation, and direct
//! printable pass-through keys (`Space`, digits, `Shift`/CapsLock ASCII), emitting exact
//! `CommittedBackspace` deltas on suffix deletions and `ContextReset` on caret jumps, selections,
//! pastes, or non-tail edits without auxiliary boolean flags.

#![cfg_attr(not(windows), allow(dead_code))]

use mei_ipc::{InputModeWire, KeyModifiers, VK_BACK, is_context_breaking_nav_vk, is_modifier_vk};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CommittedSpan {
    /// Start UTF-16 ACP of the tracked rolling context tail (`-1` while awaiting the host's
    /// first `OnEndEdit` insertion for a cold direct pass-through key).
    pub start_acp: i32,
    pub end_acp: i32,
    pub doc_len: i32,
    reported_deleted: i32,
    pub awaiting_own_end_edit: bool,
    /// Pending UTF-16 code units from unconsumed printable pass-through keys in `Zh` mode
    /// that the server already appended to `Session::neural_context`.
    pub pending_direct_utf16: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EndEditAction {
    None,
    CommittedBackspace(u32),
    ContextReset,
}

impl CommittedSpan {
    /// Records or extends the tracked rolling span after an IME commit of `span_len` UTF-16 units
    /// ending at `end_acp` in a document of length `doc_len`.
    pub(crate) fn record_commit(
        slot: &mut Option<Self>,
        end_acp: i32,
        doc_len: i32,
        span_len: i32,
    ) {
        if span_len <= 0 || end_acp < span_len || doc_len < end_acp {
            *slot = None;
            return;
        }
        let new_start = end_acp - span_len;
        let start_acp = match *slot {
            Some(prev) if prev.start_acp >= 0 => {
                let prev_end = prev.end_acp - prev.reported_deleted;
                let prev_doc = prev.doc_len - prev.reported_deleted;
                if prev_end == new_start && prev_doc + span_len == doc_len {
                    prev.start_acp
                } else {
                    new_start
                }
            }
            _ => new_start,
        };
        *slot = Some(Self {
            start_acp,
            end_acp,
            doc_len,
            reported_deleted: 0,
            awaiting_own_end_edit: true,
            pending_direct_utf16: 0,
        });
    }

    /// Normalizes pending deletions before entering (`awaiting_own_end_edit = false`) or
    /// canceling (`awaiting_own_end_edit = true`) an inline preedit composition so prior
    /// committed clauses remain contiguous when the composition finishes.
    pub(crate) fn normalize_for_composition(
        slot: &mut Option<Self>,
        awaiting_own_end_edit: bool,
    ) {
        let Some(span) = slot.as_mut() else {
            return;
        };
        if span.start_acp < 0 {
            *slot = None;
            return;
        }
        span.end_acp -= span.reported_deleted;
        span.doc_len -= span.reported_deleted;
        span.reported_deleted = 0;
        span.pending_direct_utf16 = 0;
        span.awaiting_own_end_edit = awaiting_own_end_edit;
        if span.end_acp <= span.start_acp {
            *slot = None;
        }
    }

    /// Arms `slot` for an unconsumed printable pass-through character `c` in `Zh` mode
    /// (which `mei-server` already appended to `Session::neural_context`).
    pub(crate) fn note_pending_direct_char(slot: &mut Option<Self>, c: char) {
        if c.is_control() {
            *slot = None;
            return;
        }
        let u16_len = c.len_utf16() as i32;
        match slot.as_mut() {
            Some(span) if span.start_acp >= 0 => {
                span.end_acp -= span.reported_deleted;
                span.doc_len -= span.reported_deleted;
                span.reported_deleted = 0;
                if span.end_acp <= span.start_acp {
                    *slot = Some(Self {
                        start_acp: -1,
                        end_acp: -1,
                        doc_len: -1,
                        reported_deleted: 0,
                        awaiting_own_end_edit: false,
                        pending_direct_utf16: u16_len,
                    });
                } else {
                    span.pending_direct_utf16 = span.pending_direct_utf16.saturating_add(u16_len);
                }
            }
            Some(span) => {
                span.pending_direct_utf16 = span.pending_direct_utf16.saturating_add(u16_len);
            }
            None => {
                *slot = Some(Self {
                    start_acp: -1,
                    end_acp: -1,
                    doc_len: -1,
                    reported_deleted: 0,
                    awaiting_own_end_edit: false,
                    pending_direct_utf16: u16_len,
                });
            }
        }
    }

    /// Synchronizes client `CommittedSpan` and fallback IPC actions on an unconsumed keydown
    /// (`!kr.eaten`) in lockstep with `mei-server` `handle_idle_key`:
    /// - Anchored ACP contexts (`has_edit_sink && start_acp >= 0`) defer all non-navigation
    ///   keys and shortcut chords (`Backspace`, `Ctrl+Backspace`, `Ctrl+Z`, `Ctrl+V/X/A`,
    ///   `VK_PACKET`, `Esc`, `F1..F12`) to `OnEndEdit`, avoiding premature deletions at
    ///   `acp == 0` / read-only fields and keeping `CommittedSpan` alive across no-op keys.
    /// - Unanchored non-ACP contexts (or unconfirmed cold direct-char seeds) explicitly send
    ///   `CommittedBackspace(1)` on plain `VK_BACK` and `ContextReset` on any other non-printable
    ///   key or shortcut chord so stale `neural_context` never lingers.
    pub(crate) fn on_unconsumed_keydown(
        slot: &mut Option<Self>,
        composing: bool,
        has_edit_sink: bool,
        input_mode: InputModeWire,
        vk: u16,
        ch: Option<char>,
        modifiers: KeyModifiers,
    ) -> EndEditAction {
        if input_mode == InputModeWire::En {
            *slot = None;
            return EndEditAction::None;
        }
        if composing || is_modifier_vk(vk) {
            return EndEditAction::None;
        }
        if is_context_breaking_nav_vk(vk) {
            *slot = None;
            return EndEditAction::None;
        }
        if !modifiers.has_shortcut_mod()
            && let Some(c) = ch
            && !c.is_control()
        {
            if has_edit_sink {
                Self::note_pending_direct_char(slot, c);
            } else {
                *slot = None;
            }
            return EndEditAction::None;
        }
        if has_edit_sink && slot.is_some_and(|s| s.start_acp >= 0) {
            return EndEditAction::None;
        }
        let prev = slot.take();
        if prev.is_none() && vk == VK_BACK && !modifiers.shift() && !modifiers.has_shortcut_mod() {
            EndEditAction::CommittedBackspace(1)
        } else {
            EndEditAction::ContextReset
        }
    }

    /// Classifies an external `ITfTextEditSink::OnEndEdit` observation against the active
    /// rolling span and advances/clears `slot` atomically.
    pub(crate) fn on_end_edit(
        slot: &mut Option<Self>,
        text_changed: bool,
        chg_extent: Option<(i32, i32)>,
        cur_acp: i32,
        cur_len: i32,
        new_doc_len: i32,
    ) -> EndEditAction {
        let Some(span) = slot.as_mut() else {
            return EndEditAction::None;
        };

        // 1. Cold direct pass-through seed awaiting its initial host insertion coordinates.
        if span.start_acp < 0 {
            if text_changed
                && cur_len == 0
                && span.pending_direct_utf16 > 0
                && let Some((min_s, max_l)) = chg_extent
                && min_s >= 0
                && max_l > 0
                && max_l <= span.pending_direct_utf16
                && min_s + max_l == cur_acp
                && cur_acp <= new_doc_len
            {
                span.start_acp = min_s;
                span.end_acp = cur_acp;
                span.doc_len = new_doc_len;
                span.pending_direct_utf16 -= max_l;
                return EndEditAction::None;
            }
            *slot = None;
            return EndEditAction::ContextReset;
        }

        // 2. Ignore the host's own async `OnEndEdit` echoing our just-finished commit/cancel.
        if span.awaiting_own_end_edit
            && cur_len == 0
            && cur_acp == span.end_acp
            && new_doc_len == span.doc_len
        {
            span.awaiting_own_end_edit = false;
            return EndEditAction::None;
        }
        span.awaiting_own_end_edit = false;

        let expected_acp = span.end_acp - span.reported_deleted;
        let expected_doc_len = span.doc_len - span.reported_deleted;

        // 3. Adjacent host insertion of an unconsumed printable key in `Zh` mode.
        if text_changed && cur_len == 0 && span.pending_direct_utf16 > 0 {
            let ins = cur_acp - expected_acp;
            let doc_growth = new_doc_len - expected_doc_len;
            if ins > 0
                && ins <= span.pending_direct_utf16
                && doc_growth == ins
                && chg_extent
                    .is_none_or(|(min_s, max_l)| min_s >= span.start_acp && max_l <= span.pending_direct_utf16)
            {
                span.end_acp = cur_acp;
                span.doc_len = new_doc_len;
                span.reported_deleted = 0;
                span.pending_direct_utf16 -= ins;
                return EndEditAction::None;
            }
        }

        // 4. Benign selection echo (including Chromium/RichEdit's second `OnEndEdit(text_changed=false)`
        //    right after a direct key insertion or Backspace deletion, which may arrive after a
        //    rapidly queued second direct key armed `pending_direct_utf16`).
        if !text_changed
            && cur_len == 0
            && ((cur_acp == expected_acp && new_doc_len == expected_doc_len)
                || (span.reported_deleted > 0
                    && cur_acp == span.end_acp
                    && new_doc_len == span.doc_len))
        {
            return EndEditAction::None;
        }
        span.pending_direct_utf16 = 0;

        // 5. Pure suffix deletion (`Backspace`, `Ctrl+Backspace`, `Ctrl+Z`) across rolling tail.
        let actual_deleted = span.end_acp - cur_acp;
        let doc_shrink = span.doc_len - new_doc_len;
        let is_pure_deletion = text_changed
            && cur_len == 0
            && actual_deleted > 0
            && doc_shrink == actual_deleted
            && match chg_extent {
                Some((min_start, 0)) => {
                    if cur_acp >= span.start_acp {
                        min_start >= span.start_acp
                    } else {
                        min_start == cur_acp
                    }
                }
                _ => false,
            };

        if is_pure_deletion {
            let extra = (actual_deleted - span.reported_deleted).max(0) as u32;
            span.reported_deleted = span.reported_deleted.max(actual_deleted);
            if cur_acp <= span.start_acp {
                *slot = None;
            }
            return if extra > 0 {
                EndEditAction::CommittedBackspace(extra)
            } else {
                EndEditAction::None
            };
        }

        *slot = None;
        EndEditAction::ContextReset
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn span(start: i32, end: i32, doc_len: i32) -> Option<CommittedSpan> {
        Some(CommittedSpan {
            start_acp: start,
            end_acp: end,
            doc_len,
            reported_deleted: 0,
            awaiting_own_end_edit: false,
            pending_direct_utf16: 0,
        })
    }

    #[test]
    fn on_end_edit_tracks_chromium_split_text_and_selection_backspaces() {
        let mut s = span(3, 5, 5);

        // 1st Backspace: OnTextChange([4, 4]) followed by OnSelectionChange([4, 4]).
        assert_eq!(
            CommittedSpan::on_end_edit(&mut s, true, Some((4, 0)), 4, 0, 4),
            EndEditAction::CommittedBackspace(1)
        );
        assert!(s.is_some());
        assert_eq!(
            CommittedSpan::on_end_edit(&mut s, false, None, 4, 0, 4),
            EndEditAction::None
        );
        assert!(s.is_some());

        // 2nd Backspace: OnTextChange([3, 3]) finishes the span; OnSelectionChange is a no-op.
        assert_eq!(
            CommittedSpan::on_end_edit(&mut s, true, Some((3, 0)), 3, 0, 3),
            EndEditAction::CommittedBackspace(1)
        );
        assert!(s.is_none());
        assert_eq!(
            CommittedSpan::on_end_edit(&mut s, false, None, 3, 0, 3),
            EndEditAction::None
        );
    }

    #[test]
    fn on_end_edit_deduplicates_repeated_notifications_and_surrogate_pair_backspace() {
        let mut s = span(3, 6, 6);
        // 1st Backspace deletes 1 BMP char (`6 -> 5`), followed by duplicate notification at `5`.
        assert_eq!(
            CommittedSpan::on_end_edit(&mut s, true, Some((5, 0)), 5, 0, 5),
            EndEditAction::CommittedBackspace(1)
        );
        assert_eq!(
            CommittedSpan::on_end_edit(&mut s, true, Some((5, 0)), 5, 0, 5),
            EndEditAction::None
        );
        // 2nd Backspace deletes a 2-code-unit UTF-16 emoji (`5 -> 3`).
        assert_eq!(
            CommittedSpan::on_end_edit(&mut s, true, Some((3, 0)), 3, 0, 3),
            EndEditAction::CommittedBackspace(2)
        );
        assert!(s.is_none());
    }

    #[test]
    fn unconsumed_keydown_anchored_vs_unanchored_contract() {
        const VK_ESCAPE: u16 = 0x1B;
        const VK_F2: u16 = 0x71;
        const VK_PACKET: u16 = 0xE7;
        const VK_Z: u16 = 0x5A;
        const VK_S: u16 = 0x53;

        // 1. Anchored ACP: `VK_PACKET` emoji keeps `CommittedSpan` alive so `OnEndEdit` emits
        //    `ContextReset`, preventing a subsequent `Backspace` from rolling back prior Zh words.
        let mut s = span(0, 7, 7);
        assert_eq!(
            CommittedSpan::on_unconsumed_keydown(
                &mut s,
                false,
                true,
                InputModeWire::Zh,
                VK_PACKET,
                None,
                KeyModifiers::default(),
            ),
            EndEditAction::None
        );
        assert!(s.is_some());
        assert_eq!(
            CommittedSpan::on_end_edit(&mut s, true, Some((7, 2)), 9, 0, 9),
            EndEditAction::ContextReset
        );
        assert!(s.is_none());

        // 2. Anchored ACP: no-op keys (`Esc`, `F2`, `Ctrl+S`) and `Backspace` in read-only
        //    controls emit `None` and keep `CommittedSpan` alive for subsequent `Ctrl+Backspace`.
        let mut s = span(2, 6, 6);
        for (vk, mods) in [
            (VK_ESCAPE, KeyModifiers::default()),
            (VK_F2, KeyModifiers::default()),
            (VK_S, KeyModifiers(KeyModifiers::CTRL)),
            (VK_BACK, KeyModifiers::default()),
        ] {
            assert_eq!(
                CommittedSpan::on_unconsumed_keydown(
                    &mut s,
                    false,
                    true,
                    InputModeWire::Zh,
                    vk,
                    None,
                    mods,
                ),
                EndEditAction::None
            );
            assert!(s.is_some());
        }
        assert_eq!(
            CommittedSpan::on_end_edit(&mut s, true, Some((3, 0)), 3, 0, 3),
            EndEditAction::CommittedBackspace(3)
        );

        // 3. Shared navigation VKs (`VK_LEFT`, `Ctrl+Home`) clear `CommittedSpan` in lockstep
        //    with `mei-server` `reset_context`.
        let mut s_nav = span(0, 4, 4);
        assert_eq!(
            CommittedSpan::on_unconsumed_keydown(
                &mut s_nav,
                false,
                true,
                InputModeWire::Zh,
                mei_ipc::VK_HOME,
                None,
                KeyModifiers(KeyModifiers::CTRL),
            ),
            EndEditAction::None
        );
        assert!(s_nav.is_none());

        // 4. Unanchored non-ACP fallback: plain `VK_BACK` emits `CommittedBackspace(1)`, while
        //    `Ctrl+Z`, `Ctrl+Backspace`, `VK_PACKET`, and unconfirmed direct seeds emit `ContextReset`.
        let mut unanchored = None;
        assert_eq!(
            CommittedSpan::on_unconsumed_keydown(
                &mut unanchored,
                false,
                false,
                InputModeWire::Zh,
                VK_BACK,
                None,
                KeyModifiers::default(),
            ),
            EndEditAction::CommittedBackspace(1)
        );
        for (vk, mods) in [
            (VK_Z, KeyModifiers(KeyModifiers::CTRL)),
            (VK_BACK, KeyModifiers(KeyModifiers::CTRL)),
            (VK_PACKET, KeyModifiers::default()),
        ] {
            assert_eq!(
                CommittedSpan::on_unconsumed_keydown(
                    &mut unanchored,
                    false,
                    false,
                    InputModeWire::Zh,
                    vk,
                    None,
                    mods,
                ),
                EndEditAction::ContextReset
            );
        }

        // Cold direct seed rejected by a read-only control (`start_acp == -1`) resets cleanly.
        let mut cold_seed = None;
        assert_eq!(
            CommittedSpan::on_unconsumed_keydown(
                &mut cold_seed,
                false,
                true,
                InputModeWire::Zh,
                0x33,
                Some('3'),
                KeyModifiers::default(),
            ),
            EndEditAction::None
        );
        assert_eq!(cold_seed.unwrap().start_acp, -1);
        assert_eq!(
            CommittedSpan::on_unconsumed_keydown(
                &mut cold_seed,
                false,
                true,
                InputModeWire::Zh,
                VK_BACK,
                None,
                KeyModifiers::default(),
            ),
            EndEditAction::ContextReset
        );
        assert!(cold_seed.is_none());
    }

    #[test]
    fn on_end_edit_handles_ctrl_backspace_and_ctrl_z_multi_char_deletion() {
        let mut s = span(3, 5, 5);
        assert_eq!(
            CommittedSpan::on_end_edit(&mut s, true, Some((3, 0)), 3, 0, 3),
            EndEditAction::CommittedBackspace(2)
        );
        assert!(s.is_none());

        let mut s2 = span(3, 5, 5);
        assert_eq!(
            CommittedSpan::on_end_edit(&mut s2, true, Some((2, 0)), 2, 0, 2),
            EndEditAction::CommittedBackspace(3)
        );
        assert!(s2.is_none());
    }

    #[test]
    fn on_end_edit_rejects_unrelated_deletion_mouse_click_and_forward_delete() {
        let mut s = span(10, 12, 20);
        assert_eq!(
            CommittedSpan::on_end_edit(&mut s, false, None, 2, 0, 20),
            EndEditAction::ContextReset
        );
        assert!(s.is_none());

        let mut s2 = span(10, 12, 20);
        assert_eq!(
            CommittedSpan::on_end_edit(&mut s2, true, Some((2, 0)), 2, 0, 19),
            EndEditAction::ContextReset
        );
        assert!(s2.is_none());

        let mut s3 = span(10, 12, 20);
        assert_eq!(
            CommittedSpan::on_end_edit(&mut s3, true, Some((12, 0)), 12, 0, 19),
            EndEditAction::ContextReset
        );
        assert!(s3.is_none());

        let mut s4 = Some(CommittedSpan {
            start_acp: 3,
            end_acp: 5,
            doc_len: 5,
            reported_deleted: 0,
            awaiting_own_end_edit: true,
            pending_direct_utf16: 0,
        });
        assert_eq!(
            CommittedSpan::on_end_edit(&mut s4, true, Some((3, 2)), 5, 0, 5),
            EndEditAction::None
        );
        assert!(!s4.unwrap().awaiting_own_end_edit);
    }

    #[test]
    fn on_end_edit_tolerates_chromium_diff_shift_on_adjacent_duplicate_char() {
        let mut s = span(0, 2, 3);
        assert_eq!(
            CommittedSpan::on_end_edit(&mut s, true, Some((2, 0)), 1, 0, 2),
            EndEditAction::CommittedBackspace(1)
        );
        assert!(s.is_some());
    }

    #[test]
    fn rolling_commits_and_chromium_direct_keys_preserve_span_and_sync_backspace_or_jump() {
        let mut s = None;
        // 1. Commit "你好" at [0, 2], then preedit + commit "，" at [2, 3] -> span extends to [0, 3].
        CommittedSpan::record_commit(&mut s, 2, 2, 2);
        assert_eq!(
            CommittedSpan::on_end_edit(&mut s, true, Some((0, 2)), 2, 0, 2),
            EndEditAction::None
        );
        CommittedSpan::normalize_for_composition(&mut s, false);
        CommittedSpan::record_commit(&mut s, 3, 3, 1);
        assert_eq!(s.unwrap().start_acp, 0);
        assert_eq!(s.unwrap().end_acp, 3);
        assert_eq!(
            CommittedSpan::on_end_edit(&mut s, true, Some((2, 1)), 3, 0, 3),
            EndEditAction::None
        );

        // 2. Direct pass-through '3' in Chromium: OnTextChange([3, 4]) then OnSelectionChange([4, 4])
        //    must NOT fire ContextReset and must extend span to [0, 4].
        CommittedSpan::note_pending_direct_char(&mut s, '3');
        assert_eq!(
            CommittedSpan::on_end_edit(&mut s, true, Some((3, 1)), 4, 0, 4),
            EndEditAction::None
        );
        assert_eq!(
            CommittedSpan::on_end_edit(&mut s, false, None, 4, 0, 4),
            EndEditAction::None
        );
        assert_eq!((s.unwrap().start_acp, s.unwrap().end_acp), (0, 4));

        // 3. Multi-char Ctrl+Backspace deleting "，3" ([2, 4]) still emits CommittedBackspace(2)!
        assert_eq!(
            CommittedSpan::on_end_edit(&mut s, true, Some((2, 0)), 2, 0, 2),
            EndEditAction::CommittedBackspace(2)
        );
        assert!(s.is_some());

        // 4. Subsequent mouse caret jump to 0 emits ContextReset.
        assert_eq!(
            CommittedSpan::on_end_edit(&mut s, false, None, 0, 0, 2),
            EndEditAction::ContextReset
        );
        assert!(s.is_none());
    }

    #[test]
    fn cold_direct_char_seeds_span_and_detects_subsequent_mouse_jump_or_paste() {
        let mut s = None;
        // User types direct '2' in Zh mode before any IME composition.
        CommittedSpan::note_pending_direct_char(&mut s, '2');
        assert_eq!(
            CommittedSpan::on_end_edit(&mut s, true, Some((10, 1)), 11, 0, 21),
            EndEditAction::None
        );
        // Chromium follow-up OnSelectionChange is ignored cleanly.
        assert_eq!(
            CommittedSpan::on_end_edit(&mut s, false, None, 11, 0, 21),
            EndEditAction::None
        );
        assert_eq!((s.unwrap().start_acp, s.unwrap().end_acp), (10, 11));

        // Multi-character paste at caret (doc grows by 5 without pending_direct_utf16) -> ContextReset!
        assert_eq!(
            CommittedSpan::on_end_edit(&mut s, true, Some((11, 5)), 16, 0, 26),
            EndEditAction::ContextReset
        );
        assert!(s.is_none());

        // Cold direct char followed immediately by mouse click instead of insertion -> ContextReset!
        CommittedSpan::note_pending_direct_char(&mut s, 'A');
        assert_eq!(
            CommittedSpan::on_end_edit(&mut s, false, None, 3, 0, 26),
            EndEditAction::ContextReset
        );
        assert!(s.is_none());
    }

    #[test]
    fn interleaved_selection_echo_preserves_queued_pending_direct_chars() {
        let mut s = span(0, 2, 2); // Committed `"今天"` at `[0, 2)`

        // Rapid typing of `"31"`: `'3'` inserts (`[2, 3)`), then `'1'` keydown arms
        // `pending_direct_utf16 = 1` BEFORE Chromium's `OnSelectionChange` echo from `'3'` arrives.
        CommittedSpan::note_pending_direct_char(&mut s, '3');
        assert_eq!(
            CommittedSpan::on_end_edit(&mut s, true, Some((2, 1)), 3, 0, 3),
            EndEditAction::None
        );
        CommittedSpan::note_pending_direct_char(&mut s, '1');
        assert_eq!(
            CommittedSpan::on_end_edit(&mut s, false, None, 3, 0, 3),
            EndEditAction::None
        );
        assert_eq!(s.unwrap().pending_direct_utf16, 1);

        // Now `'1'`'s actual insertion arrives: must extend span to `[0, 4)` without `ContextReset`!
        assert_eq!(
            CommittedSpan::on_end_edit(&mut s, true, Some((3, 1)), 4, 0, 4),
            EndEditAction::None
        );
        assert_eq!((s.unwrap().start_acp, s.unwrap().end_acp), (0, 4));
        assert_eq!(s.unwrap().pending_direct_utf16, 0);
    }
}
