//! Offline accuracy evaluation, causal failure tracing, user-memory scenario
//! validation, and keystroke latency benchmarking (P50 / P95 / P99).

use mei_core::decoder::DecodeResult;
use mei_core::memory::Lang;
use mei_core::session::{Engine, Session};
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
}

#[derive(Default)]
struct CatStats {
    total: usize,
    top1: usize,
    top5: usize,
    forbidden_hit: usize,
}

pub fn run_eval(engine: &mut Engine, cases_path: &Path, verbose_failures: bool) -> Result<(), Box<dyn std::error::Error>> {
    let raw = fs::read_to_string(cases_path)?;
    let suite: EvalSuite = serde_json::from_str(&raw)?;

    let saved_fuzzy = engine.config.dag.fuzzy;
    let mut by_cat: BTreeMap<String, CatStats> = BTreeMap::new();
    let mut latencies_us: Vec<u64> = Vec::with_capacity(suite.cases.len());
    let mut keystroke_latencies_us: Vec<u64> = Vec::new();
    let mut failures: Vec<(EvalCase, DecodeResult)> = Vec::new();

    for case in suite.cases {
        let fuzzy = match case.fuzzy.as_deref() {
            Some("common") => FuzzyFlags::COMMON,
            Some("all") => FuzzyFlags::ALL,
            _ => FuzzyFlags::NONE,
        };
        engine.set_fuzzy(fuzzy);
        engine.reset_context();

        // Also benchmark realistic character-by-character typing latency on daily/mixed cases.
        if matches!(case.category.as_str(), "daily" | "mixed") {
            for end in 1..=case.input.len() {
                if case.input.is_char_boundary(end) {
                    let r = engine.decode_raw(&case.input[..end], None);
                    keystroke_latencies_us.push(r.elapsed_us);
                }
            }
        }

        let res = engine.decode_raw(&case.input, None);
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

    engine.set_fuzzy(saved_fuzzy);

    println!("==================== MEI EVAL REPORT ====================");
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
        percentile(&latencies_us, 50),
        percentile(&latencies_us, 95),
        percentile(&latencies_us, 99),
        latencies_us.last().copied().unwrap_or(0),
    );
    if !keystroke_latencies_us.is_empty() {
        println!(
            "  Keystroke latency   (n={}): P50={} µs | P95={} µs | P99={} µs | Max={} µs",
            keystroke_latencies_us.len(),
            percentile(&keystroke_latencies_us, 50),
            percentile(&keystroke_latencies_us, 95),
            percentile(&keystroke_latencies_us, 99),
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
                "[{} / {}] input={:?} expected={:?}",
                case.id, case.category, case.input, case.expected
            );
            println!("  got: {}", cands.join("  "));
            if !res.top_trace.is_empty() {
                let trace: Vec<String> = res
                    .top_trace
                    .iter()
                    .map(|s| {
                        let l = if s.lang == Lang::Zh { "Z" } else { "E" };
                        format!(
                            "{}[{}..{} {l} lm={:.2} adj={:.2} py={:.2} sw={:.2} w={:.2} u1={:.2} u2={:.2} => {:.2}]",
                            s.text, s.start, s.end, s.lm_score, s.reading_adj, s.pinyin_penalty, s.switch_penalty, s.word_penalty, s.user_unigram, s.user_bigram, s.step_total
                        )
                    })
                    .collect();
                println!("  win: {}", trace.join(" -> "));
            }
        }
    }

    // Run stateful user-memory end-to-end checks on a clean scratch memory.
    run_memory_scenarios(engine);

    Ok(())
}

pub fn print_trace(engine: &Engine, input: &str) {
    let res = engine.decode_raw(input, None);
    println!(
        "Input: {:?} | {} µs | {} lattice edges",
        input, res.elapsed_us, res.lattice_edges
    );
    for (i, c) in res.candidates.iter().take(10).enumerate() {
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

fn run_memory_scenarios(engine: &mut Engine) {
    println!("\n--- User Memory Behavioral Checks ---");
    let orig_mem = std::mem::replace(
        &mut engine.memory,
        mei_core::memory::UserMemory::in_memory(Default::default()),
    );
    engine.reset_context();

    // 1. OOV English learning via raw Enter commit: "daachorse"
    let mut sess = Session::new(7);
    for c in "daachorse".chars() {
        sess.push_char(c, engine);
    }
    let committed = sess.commit_raw(engine).unwrap();
    assert_eq!(committed, "daachorse");

    // Now type mixed Chinese + newly learned OOV English word: "yongdaachorse"
    let r = engine.decode_raw("yongdaachorse", None);
    let top1 = r.candidates.first().map(|c| c.text.as_str()).unwrap_or("");
    let ok_en_learn = top1 == "用 daachorse" || top1 == "用daachorse";
    println!("  [{}] OOV English learn ('yongdaachorse' -> {:?})", if ok_en_learn { "PASS" } else { "FAIL" }, top1);

    // 2. Partial commit -> auto compound creation + jianpin recall.
    // Type "meishurufa", lock "梅" (or first char) + "输入法", check it gets learned.
    let mut sess2 = Session::new(7);
    for c in "shuishanshurufa".chars() {
        sess2.push_char(c, engine);
    }
    // Select prefix "水杉" if present, else commit segments directly via memory.
    let prefix_idx = sess2.candidates().iter().position(|c| c.text == "水杉");
    if let Some(idx) = prefix_idx {
        let partial = sess2.select_global(idx, engine);
        assert!(partial.is_none(), "expected partial commit");
        let rest_idx = sess2.candidates().iter().position(|c| c.text == "输入法").unwrap_or(0);
        let full = sess2.select_global(rest_idx, engine).unwrap_or_default();
        let r_after = engine.decode_raw("shuishanshurufa", None);
        let top1_after = r_after.candidates.first().map(|c| c.text.as_str()).unwrap_or("");
        let ok_compound = full == "水杉输入法" && top1_after == "水杉输入法";
        println!(
            "  [{}] Auto compound word ('shuishanshurufa' -> {:?})",
            if ok_compound { "PASS" } else { "FAIL" },
            top1_after
        );
    } else {
        println!("  [FAIL] Auto compound word (prefix '水杉' missing from candidates)");
    }

    // 3. Tombstone forget: forget current top-1 of "shijie" ("世界") -> disappears from top-1.
    let before = engine.decode_raw("shijie", None).candidates[0].text.clone();
    engine.memory.forget_word(&before);
    let after = engine.decode_raw("shijie", None).candidates[0].text.clone();
    let ok_forget = before != after;
    println!(
        "  [{}] Tombstone forget ('shijie': {:?} -> {:?})",
        if ok_forget { "PASS" } else { "FAIL" },
        before,
        after
    );

    engine.memory = orig_mem;
}

fn percentile(sorted: &[u64], pct: usize) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = ((sorted.len() - 1) * pct) / 100;
    sorted[idx]
}
