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

use crate::span_tracker::CommittedSpan;
use crate::{catch_unwind_res, dll_add_ref, dll_release, lock_or_recover};

/// Sentinel `TfGuidAtom` value (`#define TF_INVALID_GUIDATOM ((TfGuidAtom)0)`).
pub const TF_INVALID_GUIDATOM: u32 = 0;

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
                let mut slot = lock_or_recover(&self.committed_span);
                if !utf16.is_empty()
                    && let Ok(span_len) = i32::try_from(utf16.len())
                    && let Some((end_acp, doc_len)) =
                        query_commit_acp(&self.context, ec, &end_range)
                {
                    CommittedSpan::record_commit(&mut slot, end_acp, doc_len, span_len);
                } else {
                    *slot = None;
                }
            }
        }

        // 2. Render active inline preedit (creating composition if needed).
        if let Some(ref preedit) = self.preedit {
            CommittedSpan::normalize_for_composition(&mut lock_or_recover(&self.committed_span), false);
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
            CommittedSpan::normalize_for_composition(&mut lock_or_recover(&self.committed_span), true);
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
