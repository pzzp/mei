//! Offline accuracy evaluation, causal failure tracing, and de-contaminated
//! keystroke latency benchmarking (P50 / P95 / P99).

use mei_core::decoder::{DecodeResult, LmBackend};
use mei_core::memory::Lang;
use mei_core::session::Engine;
use mei_core::syllable::FuzzyFlags;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Deserialize)]
pub struct EvalSuite {
    pub cases: Vec<EvalCase>,
}

#[derive(Debug, Deserialize)]
pub struct EvalCase {
    pub id: String,
    pub category: String,
    pub input: String,
    pub expected: Vec<String>,
    #[serde(default)]
    pub forbidden_top1: Vec<String>,
    #[serde(default)]
    pub fuzzy: Option<String>,
    /// Rolling multi-clause document text preceding the cursor (up to ~216 chars for `Mei-15M`).
    #[serde(default)]
    pub context: Option<String>,
    /// Last 0..=2 committed words after the most recent punctuation break, giving 3-gram
    /// (`LmBackend::Ngram`) its exact production `Session::committed_history` window.
    #[serde(default)]
    pub prev_words: Vec<String>,
}

#[derive(Default)]
struct CatStats {
    total: usize,
    top1: usize,
    top5: usize,
    forbidden_hit: usize,
}

pub fn run_eval(
    engine: &mut Engine,
    cases_path: &Path,
    verbose_failures: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let raw = fs::read_to_string(cases_path)?;
    let suite: EvalSuite = serde_json::from_str(&raw)?;

    // Validate case fuzzy modes upfront before running.
    let case_fuzzies: Vec<FuzzyFlags> = suite
        .cases
        .iter()
        .map(|c| match c.fuzzy.as_deref() {
            None => Ok(FuzzyFlags::NONE),
            Some(raw) => crate::parse_fuzzy_str(raw)
                .map_err(|e| format!("unknown fuzzy mode in eval case {}: {e}", c.id)),
        })
        .collect::<Result<_, _>>()?;

    let saved_fuzzy = engine.config.dag.fuzzy;
    let saved_trace = engine.config.include_trace;

    // Warmup pass so mmap page faults do not skew the first few cases or keystrokes.
    engine.set_fuzzy(FuzzyFlags::NONE);
    engine.config.include_trace = false;
    for sample in ["zhongguo", "yongrustxieyigeshurufa", "zgrm", "woxihuan"] {
        let _ = engine.decode_raw(sample, None);
    }

    // Pass 1: Accuracy + Full-input latency (measured cleanly without prior prefix warm-up bias).
    engine.config.include_trace = verbose_failures;
    let mut by_cat: BTreeMap<String, CatStats> = BTreeMap::new();
    let mut latencies_us: Vec<u64> = Vec::with_capacity(suite.cases.len());
    let mut failures: Vec<(&EvalCase, DecodeResult)> = Vec::new();

    let mut context_cases = 0usize;
    let mut total_context_chars = 0usize;

    for (case, &fuzzy) in suite.cases.iter().zip(&case_fuzzies) {
        engine.set_fuzzy(fuzzy);
        let ctx = case.context.as_deref().unwrap_or("");
        if !ctx.is_empty() {
            context_cases += 1;
            total_context_chars += ctx.chars().count();
        }
        let prev_history: Vec<(&str, Lang)> = case
            .prev_words
            .iter()
            .map(|w| {
                let lang = if w.is_ascii() { Lang::En } else { Lang::Zh };
                (w.as_str(), lang)
            })
            .collect();

        let res = engine.decode_raw_with_context(&case.input, &prev_history, ctx);
        latencies_us.push(res.elapsed_us);

        let top1_text = res.candidates.first().map(|c| c.text.as_str()).unwrap_or("");
        let top1_ok = case.expected.iter().any(|e| e == top1_text);
        let top5_ok = res
            .candidates
            .iter()
            .take(5)
            .any(|c| case.expected.iter().any(|e| e == &c.text));
        let forbidden_bad = case.forbidden_top1.iter().any(|f| f == top1_text);

        let st = by_cat.entry(case.category.clone()).or_default();
        st.total += 1;
        if top1_ok && !forbidden_bad {
            st.top1 += 1;
        }
        if top5_ok && !forbidden_bad {
            st.top5 += 1;
        }
        if forbidden_bad {
            st.forbidden_hit += 1;
        }

        if !top1_ok || forbidden_bad {
            failures.push((case, res));
        }
    }

    // Pass 2: Incremental character-by-character typing latency benchmark (separate pass).
    engine.config.include_trace = false;
    let mut keystroke_latencies_us: Vec<u64> = Vec::new();
    for (case, &fuzzy) in suite.cases.iter().zip(&case_fuzzies) {
        if matches!(
            case.category.as_str(),
            "fuzzy" | "typo" | "jianpin" | "polyphone" | "zh_guard" | "english"
        ) {
            continue;
        }
        engine.set_fuzzy(fuzzy);
        let ctx = case.context.as_deref().unwrap_or("");
        let prev_history: Vec<(&str, Lang)> = case
            .prev_words
            .iter()
            .map(|w| {
                let lang = if w.is_ascii() { Lang::En } else { Lang::Zh };
                (w.as_str(), lang)
            })
            .collect();
        // Pre-warm preceding committed `ctx` (without touching `case.input`) so keystroke
        // timing reflects typing after committing `ctx` (`mei-lm-v3-training-spec` §1.3).
        engine.warm_neural_context(ctx);
        for end in 1..=case.input.len() {
            if case.input.is_char_boundary(end) {
                let r = engine.decode_raw_with_context(&case.input[..end], &prev_history, ctx);
                keystroke_latencies_us.push(r.elapsed_us);
            }
        }
    }

    engine.set_fuzzy(saved_fuzzy);
    engine.config.include_trace = saved_trace;

    let lm_label = match engine.lm_backend() {
        LmBackend::Ngram => "ngram (3-gram static FST)",
        LmBackend::Neural => "neural (Mei-15M Qwen3)",
    };
    println!("==================== MEI EVAL REPORT ====================");
    println!("  Suite        : {}", cases_path.display());
    println!("  LM Backend   : {lm_label}");
    if context_cases > 0 {
        println!(
            "  Long Context : {context_cases}/{} cases (avg {:.1} chars)",
            suite.cases.len(),
            total_context_chars as f64 / context_cases as f64
        );
    }
    println!("---------------------------------------------------------");
    let (mut tot, mut t1, mut t5, mut forb) = (0usize, 0usize, 0usize, 0usize);
    for (cat, st) in &by_cat {
        tot += st.total;
        t1 += st.top1;
        t5 += st.top5;
        forb += st.forbidden_hit;
        println!(
            "  {:<12} | Top-1: {:>2}/{:<2} ({:>5.1}%) | Top-5: {:>2}/{:<2} ({:>5.1}%){}",
            cat,
            st.top1,
            st.total,
            100.0 * st.top1 as f64 / st.total.max(1) as f64,
            st.top5,
            st.total,
            100.0 * st.top5 as f64 / st.total.max(1) as f64,
            if st.forbidden_hit > 0 {
                format!(" | FORBIDDEN: {}", st.forbidden_hit)
            } else {
                String::new()
            }
        );
    }
    println!("---------------------------------------------------------");
    println!(
        "  {:<12} | Top-1: {:>2}/{:<2} ({:>5.1}%) | Top-5: {:>2}/{:<2} ({:>5.1}%) | Forbidden: {}",
        "TOTAL",
        t1,
        tot,
        100.0 * t1 as f64 / tot.max(1) as f64,
        t5,
        tot,
        100.0 * t5 as f64 / tot.max(1) as f64,
        forb,
    );

    latencies_us.sort_unstable();
    keystroke_latencies_us.sort_unstable();
    println!("---------------------------------------------------------");
    println!(
        "  Full-input latency  (n={}): P50={} µs | P95={} µs | P99={} µs | Max={} µs",
        latencies_us.len(),
        percentile_nearest_rank(&latencies_us, 50),
        percentile_nearest_rank(&latencies_us, 95),
        percentile_nearest_rank(&latencies_us, 99),
        latencies_us.last().copied().unwrap_or(0),
    );
    if !keystroke_latencies_us.is_empty() {
        println!(
            "  Keystroke latency   (n={}): P50={} µs | P95={} µs | P99={} µs | Max={} µs",
            keystroke_latencies_us.len(),
            percentile_nearest_rank(&keystroke_latencies_us, 50),
            percentile_nearest_rank(&keystroke_latencies_us, 95),
            percentile_nearest_rank(&keystroke_latencies_us, 99),
            keystroke_latencies_us.last().copied().unwrap_or(0),
        );
    }
    println!("=========================================================");

    if verbose_failures && !failures.is_empty() {
        println!("\n--- Top-1 Misses & Causal Traces ({}) ---", failures.len());
        for (case, res) in &failures {
            let cands: Vec<String> = res
                .candidates
                .iter()
                .take(5)
                .enumerate()
                .map(|(i, c)| format!("{}:{}({:.1})", i + 1, c.text, c.score))
                .collect();
            println!(
                "[{} / {}] input={:?} expected={:?}{}",
                case.id,
                case.category,
                case.input,
                case.expected,
                case.context
                    .as_deref()
                    .map(|c| format!(" (ctx_chars={})", c.chars().count()))
                    .unwrap_or_default()
            );
            println!("  got: {}", cands.join("  "));
            if !res.top_trace.is_empty() {
                let trace: Vec<String> = res
                    .top_trace
                    .iter()
                    .map(|s| {
                        let l = if s.lang == Lang::Zh { "Z" } else { "E" };
                        format!(
                            "{}[{}..{} {l} lm={:.2} adj={:.2} py={:.2} sw={:.2} wp={:.2} u1={:.2} u2={:.2} => {:.2}]",
                            s.text, s.start, s.end, s.lm_score, s.reading_adj, s.pinyin_penalty, s.switch_penalty, s.word_penalty, s.user_unigram, s.user_bigram, s.step_total
                        )
                    })
                    .collect();
                println!("  win: {}", trace.join(" -> "));
            }
        }
    }

    if forb > 0 {
        let hits: Vec<String> = failures
            .iter()
            .filter_map(|(case, res)| {
                let top1 = res.candidates.first().map(|c| c.text.as_str()).unwrap_or("");
                case.forbidden_top1
                    .iter()
                    .any(|f| f == top1)
                    .then(|| format!("{} (got {:?})", case.id, top1))
            })
            .collect();
        println!("FORBIDDEN_TOP1 hits ({forb}): {}", hits.join(", "));
        return Err(format!("{forb} eval case(s) hit forbidden_top1: {}", hits.join(", ")).into());
    }

    Ok(())
}

pub fn print_trace(
    engine: &Engine,
    input: &str,
    prev_word: Option<&str>,
    context_text: Option<&str>,
) {
    let prev_history: Vec<(&str, Lang)> = prev_word
        .into_iter()
        .flat_map(str::split_whitespace)
        .map(|w| {
            let lang = if w.is_ascii() { Lang::En } else { Lang::Zh };
            (w, lang)
        })
        .collect();
    let res =
        engine.decode_raw_with_context(input, &prev_history, context_text.unwrap_or(""));
    println!(
        "Input: {:?} | lm={} | {} µs | {} lattice edges",
        input,
        engine.lm_backend().as_str(),
        res.elapsed_us,
        res.lattice_edges
    );
    for (i, c) in res.candidates.iter().take(12).enumerate() {
        println!(
            "  {:>2}. {:<20} (score={:>6.2}, consumed={}/{}, kind={:?})",
            i + 1,
            c.text,
            c.score,
            c.consumed_bytes,
            input.len(),
            c.kind
        );
    }
    if !res.top_trace.is_empty() {
        println!("Winning path breakdown:");
        for s in &res.top_trace {
            println!(
                "  [{}..{}] {:<8} ({:?}) | lm={:>6.2} adj={:>5.2} py={:>5.2} sw={:>5.2} wp={:>5.2} u1={:>4.2} u2={:>4.2} => {:>6.2}",
                s.start,
                s.end,
                s.text,
                s.lang,
                s.lm_score,
                s.reading_adj,
                s.pinyin_penalty,
                s.switch_penalty,
                s.word_penalty,
                s.user_unigram,
                s.user_bigram,
                s.step_total
            );
        }
    }
}

/// Nearest-rank percentile (never under-reports P95/P99).
fn percentile_nearest_rank(sorted: &[u64], pct: usize) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let rank = (sorted.len() * pct).div_ceil(100);
    let idx = rank.saturating_sub(1).min(sorted.len() - 1);
    sorted[idx]
}
