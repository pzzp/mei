//! Synchronous TSF `ITfEditSession` implementation for applying commit text,
//! inline preedit, display attributes, caret positioning, and screen rect queries.

use std::mem::ManuallyDrop;
use std::ptr;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use mei_ipc::{CaretRect, PreeditPayload};
use windows::Win32::Foundation::{FALSE, RECT};
use windows::Win32::System::Variant::VARIANT;
use windows::Win32::UI::HiDpi::GetDpiForWindow;
use windows::Win32::UI::TextServices::{
    GUID_PROP_ATTRIBUTE, INSERT_TEXT_AT_SELECTION_FLAGS, ITfComposition, ITfCompositionSink,
    ITfContext, ITfContextComposition, ITfEditSession, ITfEditSession_Impl, ITfInsertAtSelection,
    ITfRange, ITfRangeACP, TF_AE_NONE, TF_ANCHOR_END, TF_ANCHOR_START, TF_IAS_QUERYONLY,
    TF_SELECTION, TF_SELECTIONSTYLE,
};
use windows_core::{BOOL, Interface, Result, implement};

use crate::{catch_unwind_res, dll_add_ref, dll_release, lock_or_recover};

/// Sentinel `TfGuidAtom` value (`#define TF_INVALID_GUIDATOM ((TfGuidAtom)0)`).
pub const TF_INVALID_GUIDATOM: u32 = 0;

/// UTF-16 ACP extent of the most recent non-composing commit in the active `ITfContext`,
/// shared between `ITfKeyEventSink` (`VK_BACK`) and `ITfTextEditSink::OnEndEdit` so both
/// paths deduplicate through one monotonic `reported_deleted` counter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CommittedSpan {
    pub start_acp: i32,
    pub end_acp: i32,
    pub doc_len: i32,
    pub reported_deleted: i32,
    pub awaiting_own_end_edit: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EndEditAction {
    None,
    CommittedBackspace(u32),
    ContextReset,
}

impl CommittedSpan {
    /// Classifies an external `ITfTextEditSink::OnEndEdit` observation against the active
    /// committed span and advances/clears `slot` atomically.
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

        // Ignore the host's own async `OnEndEdit` echoing our just-finished commit.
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
        if !text_changed
            && cur_len == 0
            && ((cur_acp == expected_acp && new_doc_len == expected_doc_len)
                || (span.reported_deleted > 0
                    && cur_acp == span.end_acp
                    && new_doc_len == span.doc_len))
        {
            return EndEditAction::None;
        }

        let actual_deleted = span.end_acp - cur_acp;
        let doc_shrink = span.doc_len - new_doc_len;
        let is_pure_deletion = text_changed
            && cur_len == 0
            && actual_deleted > 0
            && doc_shrink == actual_deleted
            && match chg_extent {
                Some((min_start, max_len)) if max_len == 0 => {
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

#[implement(ITfEditSession)]
pub struct ApplyKeyEditSession {
    context: ITfContext,
    composition: Rc<Mutex<Option<ITfComposition>>>,
    committed_span: Rc<Mutex<Option<CommittedSpan>>>,
    composition_sink: ITfCompositionSink,
    commit_text: Option<String>,
    preedit: Option<PreeditPayload>,
    input_atom: u32,
    locked_atom: u32,
    caret_out: Arc<Mutex<Option<CaretRect>>>,
}

impl ApplyKeyEditSession {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        context: ITfContext,
        composition: Rc<Mutex<Option<ITfComposition>>>,
        committed_span: Rc<Mutex<Option<CommittedSpan>>>,
        composition_sink: ITfCompositionSink,
        commit_text: Option<String>,
        preedit: Option<PreeditPayload>,
        atoms: (u32, u32),
        caret_out: Arc<Mutex<Option<CaretRect>>>,
    ) -> Self {
        dll_add_ref();
        Self {
            context,
            composition,
            committed_span,
            composition_sink,
            commit_text,
            preedit,
            input_atom: atoms.0,
            locked_atom: atoms.1,
            caret_out,
        }
    }

    fn run(&self, ec: u32) -> Result<()> {
        // 1. Commit text (finishing active composition or inserting directly at selection).
        if let Some(ref commit) = self.commit_text {
            let utf16: Vec<u16> = commit.encode_utf16().collect();
            let existing = lock_or_recover(&self.composition).take();
            let end_range = if let Some(comp) = existing {
                let range = unsafe { comp.GetRange() }?;
                unsafe { range.SetText(ec, 0, &utf16) }?;
                if let Ok(prop) = unsafe { self.context.GetProperty(&GUID_PROP_ATTRIBUTE) } {
                    let _ = unsafe { prop.Clear(ec, &range) };
                }
                let end_range = unsafe { range.Clone() }?;
                unsafe { end_range.Collapse(ec, TF_ANCHOR_END) }?;
                unsafe { set_caret_selection(&self.context, ec, end_range.clone()) }?;
                unsafe { comp.EndComposition(ec) }?;
                end_range
            } else {
                let insert: ITfInsertAtSelection = self.context.cast()?;
                let range = unsafe {
                    insert.InsertTextAtSelection(ec, INSERT_TEXT_AT_SELECTION_FLAGS(0), &utf16)
                }?;
                unsafe { range.Collapse(ec, TF_ANCHOR_END) }?;
                unsafe { set_caret_selection(&self.context, ec, range.clone()) }?;
                range
            };

            if self.preedit.is_none() {
                let span = if !utf16.is_empty()
                    && let Ok(span_len) = i32::try_from(utf16.len())
                    && let Some((end_acp, doc_len)) =
                        query_commit_acp(&self.context, ec, &end_range)
                    && end_acp >= span_len
                {
                    Some(CommittedSpan {
                        start_acp: end_acp - span_len,
                        end_acp,
                        doc_len,
                        reported_deleted: 0,
                        awaiting_own_end_edit: true,
                    })
                } else {
                    None
                };
                *lock_or_recover(&self.committed_span) = span;
            }
        }

        // 2. Render active inline preedit (creating composition if needed).
        if let Some(ref preedit) = self.preedit {
            *lock_or_recover(&self.committed_span) = None;
            let utf16: Vec<u16> = preedit.text.encode_utf16().collect();
            let total_utf16 = utf16.len() as u32;

            let existing = lock_or_recover(&self.composition).clone();
            let comp = match existing {
                Some(c) => c,
                None => {
                    let insert: ITfInsertAtSelection = self.context.cast()?;
                    let insert_range =
                        unsafe { insert.InsertTextAtSelection(ec, TF_IAS_QUERYONLY, &[]) }?;
                    let ctx_comp: ITfContextComposition = self.context.cast()?;
                    let new_comp = unsafe {
                        ctx_comp.StartComposition(ec, &insert_range, &self.composition_sink)
                    }?;
                    *lock_or_recover(&self.composition) = Some(new_comp.clone());
                    new_comp
                }
            };

            let range = unsafe { comp.GetRange() }?;
            unsafe { range.SetText(ec, 0, &utf16) }?;

            // Apply display attributes: solid underline on locked prefix, dotted on input tail.
            if let Ok(prop) = unsafe { self.context.GetProperty(&GUID_PROP_ATTRIBUTE) } {
                let _ = unsafe { prop.Clear(ec, &range) };
                let locked = preedit.locked_utf16.min(total_utf16);

                if locked > 0 && self.locked_atom != TF_INVALID_GUIDATOM {
                    let seg = unsafe { range.Clone() }?;
                    unsafe { seg.Collapse(ec, TF_ANCHOR_START) }?;
                    let mut shifted = 0i32;
                    unsafe { seg.ShiftEnd(ec, locked as i32, &mut shifted, ptr::null()) }?;
                    let var = VARIANT::from(self.locked_atom as i32);
                    let _ = unsafe { prop.SetValue(ec, &seg, &var) };
                }

                if locked < total_utf16 && self.input_atom != TF_INVALID_GUIDATOM {
                    let seg = unsafe { range.Clone() }?;
                    if locked > 0 {
                        let mut shifted = 0i32;
                        unsafe { seg.ShiftStart(ec, locked as i32, &mut shifted, ptr::null()) }?;
                    }
                    let var = VARIANT::from(self.input_atom as i32);
                    let _ = unsafe { prop.SetValue(ec, &seg, &var) };
                }
            }

            // Place caret at `cursor_utf16` within the preedit range.
            let cursor = preedit.cursor_utf16.min(total_utf16);
            let caret_range = unsafe { range.Clone() }?;
            if cursor == total_utf16 {
                unsafe { caret_range.Collapse(ec, TF_ANCHOR_END) }?;
            } else {
                unsafe { caret_range.Collapse(ec, TF_ANCHOR_START) }?;
                if cursor > 0 {
                    let mut shifted = 0i32;
                    unsafe { caret_range.ShiftEnd(ec, cursor as i32, &mut shifted, ptr::null()) }?;
                    unsafe { caret_range.Collapse(ec, TF_ANCHOR_END) }?;
                }
            }
            unsafe { set_caret_selection(&self.context, ec, caret_range.clone()) }?;

            // Query screen-space bounding rect for candidate popup positioning.
            if let Some(rect) = query_caret_rect(&self.context, ec, &range, &caret_range) {
                *lock_or_recover(&self.caret_out) = Some(rect);
            }
            return Ok(());
        }

        // 3. No commit and no preedit: cancel and end any active composition (e.g. Escape).
        if self.commit_text.is_none()
            && let Some(comp) = lock_or_recover(&self.composition).take()
        {
            *lock_or_recover(&self.committed_span) = None;
            if let Ok(range) = unsafe { comp.GetRange() } {
                if let Ok(prop) = unsafe { self.context.GetProperty(&GUID_PROP_ATTRIBUTE) } {
                    let _ = unsafe { prop.Clear(ec, &range) };
                }
                let _ = unsafe { range.SetText(ec, 0, &[]) };
                let _ = unsafe { range.Collapse(ec, TF_ANCHOR_END) };
                let _ = unsafe { set_caret_selection(&self.context, ec, range) };
            }
            unsafe { comp.EndComposition(ec) }?;
        }

        Ok(())
    }
}

impl Drop for ApplyKeyEditSession {
    fn drop(&mut self) {
        dll_release();
    }
}

impl ITfEditSession_Impl for ApplyKeyEditSession_Impl {
    fn DoEditSession(&self, ec: u32) -> Result<()> {
        catch_unwind_res(|| self.run(ec))
    }
}

unsafe fn set_caret_selection(context: &ITfContext, ec: u32, range: ITfRange) -> Result<()> {
    let mut sel = [TF_SELECTION {
        range: ManuallyDrop::new(Some(range)),
        style: TF_SELECTIONSTYLE {
            ase: TF_AE_NONE,
            fInterimChar: FALSE,
        },
    }];
    let res = unsafe { context.SetSelection(ec, &sel) };
    unsafe { ManuallyDrop::drop(&mut sel[0].range) };
    res
}

fn query_caret_rect(
    context: &ITfContext,
    ec: u32,
    comp_range: &ITfRange,
    caret_range: &ITfRange,
) -> Option<CaretRect> {
    let view = unsafe { context.GetActiveView() }.ok()?;
    let mut rc = RECT::default();
    let mut clipped = BOOL(0);

    let got_rect = unsafe { view.GetTextExt(ec, comp_range, &mut rc, &mut clipped) }.is_ok()
        || unsafe { view.GetTextExt(ec, caret_range, &mut rc, &mut clipped) }.is_ok();
    if !got_rect {
        return None;
    }

    let dpi = unsafe { view.GetWnd() }
        .ok()
        .and_then(|hwnd| {
            if hwnd.0.is_null() {
                None
            } else {
                let d = unsafe { GetDpiForWindow(hwnd) };
                (d > 0).then_some(d)
            }
        })
        .unwrap_or(96);

    Some(CaretRect {
        left: rc.left,
        top: rc.top,
        right: rc.right,
        bottom: rc.bottom,
        dpi,
    })
}

fn query_commit_acp(context: &ITfContext, ec: u32, end_range: &ITfRange) -> Option<(i32, i32)> {
    let end_acp_range: ITfRangeACP = end_range.cast().ok()?;
    let (mut end_acp, mut end_cch) = (0i32, 0i32);
    unsafe { end_acp_range.GetExtent(&mut end_acp, &mut end_cch) }.ok()?;

    let doc_end = unsafe { context.GetEnd(ec) }.ok()?;
    let doc_end_acp: ITfRangeACP = doc_end.cast().ok()?;
    let (mut doc_len, mut doc_cch) = (0i32, 0i32);
    unsafe { doc_end_acp.GetExtent(&mut doc_len, &mut doc_cch) }.ok()?;

    (end_acp >= 0 && doc_len >= end_acp).then_some((end_acp, doc_len))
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
    fn on_end_edit_deduplicates_key_sink_backspace_and_handles_surrogate_extra() {
        let mut s = span(3, 5, 5);
        // Key sink already reported 1 UTF-16 deletion synchronously.
        s.as_mut().unwrap().reported_deleted = 1;
        // Host fires OnEndEdit for that 1 UTF-16 deletion -> must NOT double-report.
        assert_eq!(
            CommittedSpan::on_end_edit(&mut s, true, Some((4, 0)), 4, 0, 4),
            EndEditAction::None
        );
        assert!(s.is_some());

        // If a single Backspace actually deleted 2 UTF-16 units (surrogate pair), report the +1 delta.
        let mut s2 = span(3, 5, 5);
        s2.as_mut().unwrap().reported_deleted = 1;
        assert_eq!(
            CommittedSpan::on_end_edit(&mut s2, true, Some((3, 0)), 3, 0, 3),
            EndEditAction::CommittedBackspace(1)
        );
        assert!(s2.is_none());
    }

    #[test]
    fn on_end_edit_handles_ctrl_backspace_and_ctrl_z_multi_char_deletion() {
        // Delete exact committed word [3, 5].
        let mut s = span(3, 5, 5);
        assert_eq!(
            CommittedSpan::on_end_edit(&mut s, true, Some((3, 0)), 3, 0, 3),
            EndEditAction::CommittedBackspace(2)
        );
        assert!(s.is_none());

        // Ctrl+Backspace deleting across start_acp ([2, 5] after committing [3, 5]).
        let mut s2 = span(3, 5, 5);
        assert_eq!(
            CommittedSpan::on_end_edit(&mut s2, true, Some((2, 0)), 2, 0, 2),
            EndEditAction::CommittedBackspace(3)
        );
        assert!(s2.is_none());
    }

    #[test]
    fn on_end_edit_rejects_unrelated_deletion_mouse_click_and_forward_delete() {
        // Mouse click moves caret away without text change -> ContextReset.
        let mut s = span(10, 12, 20);
        assert_eq!(
            CommittedSpan::on_end_edit(&mut s, false, None, 2, 0, 20),
            EndEditAction::ContextReset
        );
        assert!(s.is_none());

        // Unrelated deletion far earlier in the doc (doc shrank by 1, not 10) -> ContextReset.
        let mut s2 = span(10, 12, 20);
        assert_eq!(
            CommittedSpan::on_end_edit(&mut s2, true, Some((2, 0)), 2, 0, 19),
            EndEditAction::ContextReset
        );
        assert!(s2.is_none());

        // Forward Delete after the committed word (caret stays at 12, doc shrinks 20 -> 19) -> ContextReset.
        let mut s3 = span(10, 12, 20);
        assert_eq!(
            CommittedSpan::on_end_edit(&mut s3, true, Some((12, 0)), 12, 0, 19),
            EndEditAction::ContextReset
        );
        assert!(s3.is_none());

        // Async own-commit echo is ignored once without clearing the span.
        let mut s4 = Some(CommittedSpan {
            start_acp: 3,
            end_acp: 5,
            doc_len: 5,
            reported_deleted: 0,
            awaiting_own_end_edit: true,
        });
        assert_eq!(
            CommittedSpan::on_end_edit(&mut s4, true, Some((3, 2)), 5, 0, 5),
            EndEditAction::None
        );
        assert!(!s4.unwrap().awaiting_own_end_edit);
    }

    #[test]
    fn on_end_edit_tolerates_chromium_diff_shift_on_adjacent_duplicate_char() {
        // Document "营建|建" (committed "营建" at [0, 2], doc_len 3); backspacing "建" leaves
        // "营|建" (caret at 1, doc_len 2), while prefix/suffix diff places change at [2, 2].
        let mut s = span(0, 2, 3);
        assert_eq!(
            CommittedSpan::on_end_edit(&mut s, true, Some((2, 0)), 1, 0, 2),
            EndEditAction::CommittedBackspace(1)
        );
        assert!(s.is_some());
    }
}
