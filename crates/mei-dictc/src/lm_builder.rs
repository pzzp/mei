//! Streaming ARPA 3-gram compiler for `mei_core::lm::StaticLm`.
//!
//! Reads `\1-grams:`, `\2-grams:`, and `\3-grams:` from a standard ARPA file, converts
//! log10 probabilities/backoffs to natural-log space (`* LN_10`), and writes a zero-copy
//! `MAGIC_LM` image. ARPA inputs containing only 1-grams/2-grams compile cleanly with an
//! empty 3-gram section.

use crate::CompileError;
use mei_core::format::{hash_word, quantize_ln, serialize_image, LmBigram, LmUnigram, MAGIC_LM};
use mei_core::lm::StaticLm;
use std::collections::HashMap;
use std::fs::File;
use std::hash::{BuildHasher, Hasher};
use std::io::{BufRead, BufReader};
use std::path::Path;

const MAX_PREALLOC_UNIGRAMS: usize = 1_000_000;
const MAX_PREALLOC_BIGRAMS: usize = 8_000_000;
const MAX_PREALLOC_TRIGRAMS: usize = 4_000_000;

#[derive(Debug, Clone, Default)]
pub struct LmBuildOptions {
    /// Optional lower bound on natural-log bigram probability `ln P(curr | prev)`.
    /// Bigrams below this threshold are pruned during compilation.
    pub min_bigram_ln: Option<f32>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LmBuildStats {
    pub unigram_count: usize,
    pub bigram_count: usize,
    pub trigram_count: usize,
    pub skipped_bigrams: usize,
    pub pruned_bigrams: usize,
    pub skipped_trigrams: usize,
    pub hash_collisions: usize,
    pub image_bytes: usize,
}

/// Fast non-cryptographic hasher for the compile-time `word -> lm_id` lookup map.
#[derive(Default)]
struct FastHashBuilder;

struct FastHasher(u64);

impl BuildHasher for FastHashBuilder {
    type Hasher = FastHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FastHasher(0xcbf2_9ce4_8422_2325)
    }
}

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut h = self.0;
        h ^= h >> 30;
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= h >> 27;
        h
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        self.0 = h;
    }
}

/// Compiles a 3-gram `StaticLm` image from a buffered ARPA stream.
pub fn build_lm_from_reader<R: BufRead>(
    mut reader: R,
    opts: &LmBuildOptions,
) -> Result<(Vec<u8>, LmBuildStats), CompileError> {
    let mut line = String::with_capacity(256);
    let mut est_unigrams = 0usize;
    let mut est_bigrams = 0usize;
    let mut est_trigrams = 0usize;

    // Phase 1: locate `\1-grams:` while optionally reading `\data\` counts for pre-allocation.
    let mut found_unigrams = false;
    let mut first_line = true;
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        let raw = if first_line {
            first_line = false;
            line.strip_prefix('\u{feff}').unwrap_or(&line)
        } else {
            &line
        };
        let s = raw.trim();
        if s == "\\1-grams:" {
            found_unigrams = true;
            break;
        }
        if let Some(rest) = s.strip_prefix("ngram 1=") {
            if let Ok(n) = rest.trim().parse::<usize>() {
                est_unigrams = n.min(MAX_PREALLOC_UNIGRAMS);
            }
        } else if let Some(rest) = s.strip_prefix("ngram 2=") {
            if let Ok(n) = rest.trim().parse::<usize>() {
                est_bigrams = n.min(MAX_PREALLOC_BIGRAMS);
            }
        } else if let Some(rest) = s.strip_prefix("ngram 3=")
            && let Ok(n) = rest.trim().parse::<usize>()
        {
            est_trigrams = n.min(MAX_PREALLOC_TRIGRAMS);
        }
    }

    if !found_unigrams {
        return Err(CompileError::Parse(
            "ARPA input missing `\\1-grams:` section".into(),
        ));
    }

    // Phase 2: stream `\1-grams:`.
    let mut raw_unigrams: Vec<(u64, String, LmUnigram)> = Vec::with_capacity(est_unigrams);
    let mut reached_bigrams = false;
    let mut saw_end = false;

    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        let s = line.trim();
        if s.is_empty() {
            continue;
        }
        if s.starts_with('\\') {
            if s == "\\2-grams:" {
                reached_bigrams = true;
            } else if s == "\\end\\" {
                saw_end = true;
            }
            break;
        }

        let (prob_s, word, bo_s) = split_unigram_line(s).ok_or_else(|| {
            CompileError::Parse(format!("malformed ARPA 1-gram line: {s:?}"))
        })?;
        let ln_prob = parse_arpa_ln(prob_s, "1-gram prob")?;
        let ln_bo = match bo_s {
            Some(bs) => parse_arpa_ln(bs, "1-gram backoff")?,
            None => 0.0,
        };

        let entry = LmUnigram {
            log_prob_q: quantize_ln(ln_prob),
            backoff_q: quantize_ln(ln_bo),
        };
        raw_unigrams.push((hash_word(word), word.to_owned(), entry));
    }

    // Sort unigrams by hash (descending prob on collisions so higher-prob word wins)
    // and build temporary `word -> lm_id` table.
    raw_unigrams.sort_unstable_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| b.2.log_prob_q.cmp(&a.2.log_prob_q))
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| b.2.backoff_q.cmp(&a.2.backoff_q))
    });

    let mut unigram_hashes: Vec<u64> = Vec::with_capacity(raw_unigrams.len());
    let mut unigram_entries: Vec<LmUnigram> = Vec::with_capacity(raw_unigrams.len());
    let mut word_to_id: HashMap<String, u32, FastHashBuilder> =
        HashMap::with_capacity_and_hasher(raw_unigrams.len(), FastHashBuilder);
    let mut hash_collisions = 0usize;
    let mut prev_word = String::new();

    for (h, word, entry) in raw_unigrams {
        if let Some(&last_h) = unigram_hashes.last()
            && last_h == h
        {
            if word != prev_word {
                hash_collisions += 1;
            }
            continue;
        }
        let lm_id = u32::try_from(unigram_hashes.len())
            .map_err(|_| CompileError::InvalidInput("LM unigram count exceeds u32".into()))?;
        unigram_hashes.push(h);
        unigram_entries.push(entry);
        prev_word.clone_from(&word);
        word_to_id.insert(word, lm_id);
    }

    // Phase 3: stream `\2-grams:` (probability + 3-gram backoff).
    let mut raw_bigrams: Vec<(u64, LmBigram)> = Vec::with_capacity(if reached_bigrams {
        est_bigrams
    } else {
        0
    });
    let mut skipped_bigrams = 0usize;
    let mut pruned_bigrams = 0usize;
    let mut reached_trigrams = false;

    if reached_bigrams {
        let min_bigram_ln = opts.min_bigram_ln;
        loop {
            line.clear();
            if reader.read_line(&mut line)? == 0 {
                break;
            }
            let s = line.trim();
            if s.is_empty() {
                continue;
            }
            if s.starts_with('\\') {
                if s == "\\3-grams:" {
                    reached_trigrams = true;
                } else if s == "\\end\\" {
                    saw_end = true;
                }
                break;
            }

            let (prob_s, prev, curr, bo_s) = split_bigram_line(s).ok_or_else(|| {
                CompileError::Parse(format!("malformed ARPA 2-gram line: {s:?}"))
            })?;
            let (Some(&prev_id), Some(&curr_id)) = (word_to_id.get(prev), word_to_id.get(curr)) else {
                skipped_bigrams += 1;
                continue;
            };
            let ln_prob = parse_arpa_ln(prob_s, "2-gram prob")?;
            let ln_bo = match bo_s {
                Some(bs) => parse_arpa_ln(bs, "2-gram backoff")?,
                None => 0.0,
            };
            if let Some(min_ln) = min_bigram_ln
                && ln_prob < min_ln
            {
                pruned_bigrams += 1;
                continue;
            }

            let key = ((prev_id as u64) << 32) | (curr_id as u64);
            raw_bigrams.push((
                key,
                LmBigram {
                    log_prob_q: quantize_ln(ln_prob),
                    backoff_q: quantize_ln(ln_bo),
                },
            ));
        }
    }

    raw_bigrams.sort_unstable_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| b.1.log_prob_q.cmp(&a.1.log_prob_q))
            .then_with(|| b.1.backoff_q.cmp(&a.1.backoff_q))
    });
    let mut bigram_keys: Vec<u64> = Vec::with_capacity(raw_bigrams.len());
    let mut bigram_entries: Vec<LmBigram> = Vec::with_capacity(raw_bigrams.len());
    for (k, entry) in raw_bigrams {
        if bigram_keys.last() == Some(&k) {
            continue;
        }
        bigram_keys.push(k);
        bigram_entries.push(entry);
    }

    // Phase 4: stream `\3-grams:`, indexing prefix `(w0, w1)` directly into `bigram_keys`.
    let mut raw_trigrams: Vec<(u64, i16)> = Vec::with_capacity(if reached_trigrams {
        est_trigrams
    } else {
        0
    });
    let mut skipped_trigrams = 0usize;

    if reached_trigrams {
        loop {
            line.clear();
            if reader.read_line(&mut line)? == 0 {
                break;
            }
            let s = line.trim();
            if s.is_empty() {
                continue;
            }
            if s.starts_with('\\') {
                if s == "\\end\\" {
                    saw_end = true;
                }
                // Stop at `\4-grams:` or `\end\`.
                break;
            }

            let (prob_s, w0, w1, w2) = split_trigram_line(s).ok_or_else(|| {
                CompileError::Parse(format!("malformed ARPA 3-gram line: {s:?}"))
            })?;
            let (Some(&id0), Some(&id1), Some(&id2)) =
                (word_to_id.get(w0), word_to_id.get(w1), word_to_id.get(w2))
            else {
                skipped_trigrams += 1;
                continue;
            };
            let ln_prob = parse_arpa_ln(prob_s, "3-gram prob")?;

            let bg_key = ((id0 as u64) << 32) | (id1 as u64);
            let Ok(bg_idx) = bigram_keys.binary_search(&bg_key) else {
                skipped_trigrams += 1;
                continue;
            };
            let bg_id = u32::try_from(bg_idx)
                .map_err(|_| CompileError::InvalidInput("LM bigram count exceeds u32".into()))?;
            let tri_key = ((bg_id as u64) << 32) | (id2 as u64);
            raw_trigrams.push((tri_key, quantize_ln(ln_prob)));
        }
    }

    while !saw_end {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        if line.trim() == "\\end\\" {
            saw_end = true;
        }
    }
    if !saw_end {
        return Err(CompileError::Parse(
            "truncated ARPA input missing \\end\\".into(),
        ));
    }

    drop(word_to_id);

    raw_trigrams.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
    let mut trigram_keys: Vec<u64> = Vec::with_capacity(raw_trigrams.len());
    let mut trigram_probs: Vec<i16> = Vec::with_capacity(raw_trigrams.len());
    for (k, p) in raw_trigrams {
        if trigram_keys.last() == Some(&k) {
            continue;
        }
        trigram_keys.push(k);
        trigram_probs.push(p);
    }

    assert_eq!(unigram_hashes.len(), unigram_entries.len());
    assert_eq!(bigram_keys.len(), bigram_entries.len());
    assert_eq!(trigram_keys.len(), trigram_probs.len());

    let bytes = serialize_image(
        MAGIC_LM,
        0,
        &[
            bytemuck::cast_slice(&unigram_hashes),
            bytemuck::cast_slice(&unigram_entries),
            bytemuck::cast_slice(&bigram_keys),
            bytemuck::cast_slice(&bigram_entries),
            bytemuck::cast_slice(&trigram_keys),
            bytemuck::cast_slice(&trigram_probs),
        ],
    );

    // Contract verification against `mei_core::lm::StaticLm`.
    StaticLm::from_bytes(&bytes)?;

    let stats = LmBuildStats {
        unigram_count: unigram_hashes.len(),
        bigram_count: bigram_keys.len(),
        trigram_count: trigram_keys.len(),
        skipped_bigrams,
        pruned_bigrams,
        skipped_trigrams,
        hash_collisions,
        image_bytes: bytes.len(),
    };
    Ok((bytes, stats))
}

/// Streams an ARPA file from disk and compiles it into a `StaticLm` image in memory.
pub fn build_lm_from_file<P: AsRef<Path>>(
    path: P,
    opts: &LmBuildOptions,
) -> Result<(Vec<u8>, LmBuildStats), CompileError> {
    let file = File::open(path)?;
    let reader = BufReader::with_capacity(256 * 1024, file);
    build_lm_from_reader(reader, opts)
}

/// Streams an ARPA file from `arpa_path` and writes the compiled `.meilm` image to `out_path`.
pub fn write_lm_from_arpa<P: AsRef<Path>, Q: AsRef<Path>>(
    arpa_path: P,
    out_path: Q,
    opts: &LmBuildOptions,
) -> Result<LmBuildStats, CompileError> {
    let (bytes, stats) = build_lm_from_file(arpa_path, opts)?;
    crate::write_image_atomic(out_path.as_ref(), &bytes)?;
    Ok(stats)
}

#[inline]
fn parse_arpa_ln(s: &str, kind: &str) -> Result<f32, CompileError> {
    let v: f64 = s
        .parse()
        .map_err(|_| CompileError::Parse(format!("invalid ARPA {kind}: {s:?}")))?;
    if v.is_nan() || (v.is_sign_positive() && v.is_infinite()) {
        return Err(CompileError::Parse(format!(
            "non-finite ARPA {kind}: {s:?}"
        )));
    }
    if v.is_infinite() {
        return Ok(-32.0);
    }
    let ln = v * std::f64::consts::LN_10;
    if ln.is_sign_positive() && (!ln.is_finite() || ln > f32::MAX as f64) {
        return Err(CompileError::Parse(format!(
            "ARPA {kind} overflow: {s:?}"
        )));
    }
    if !ln.is_finite() || ln <= -32.0 {
        return Ok(-32.0);
    }
    Ok(ln as f32)
}

#[inline]
fn split_unigram_line(s: &str) -> Option<(&str, &str, Option<&str>)> {
    let mut it = s.trim().split_ascii_whitespace();
    let prob = it.next()?;
    let word = it.next()?;
    let bo = it.next();
    if it.next().is_some() {
        return None;
    }
    Some((prob, word, bo))
}

#[inline]
fn split_bigram_line(s: &str) -> Option<(&str, &str, &str, Option<&str>)> {
    let mut it = s.trim().split_ascii_whitespace();
    let prob = it.next()?;
    let prev = it.next()?;
    let curr = it.next()?;
    let bo = it.next();
    if it.next().is_some() {
        return None;
    }
    Some((prob, prev, curr, bo))
}

#[inline]
fn split_trigram_line(s: &str) -> Option<(&str, &str, &str, &str)> {
    let mut it = s.trim().split_ascii_whitespace();
    let prob = it.next()?;
    let w0 = it.next()?;
    let w1 = it.next()?;
    let w2 = it.next()?;
    let _bo = it.next();
    if it.next().is_some() {
        return None;
    }
    Some((prob, w0, w1, w2))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::LN_10;
    use std::io::Cursor;

    const SAMPLE_ARPA: &str = "\
\\data\\
ngram 1=4
ngram 2=3
ngram 3=1

\\1-grams:
-1.0\t我\t-0.3
-1.5\t爱\t-0.2
-2.0\t中国\t-0.1
-3.0\t编程

\\2-grams:
-0.5\t我 爱\t-0.1
-0.4\t爱 中国
-2.5\t我 编程
-0.8\t我 未知词

\\3-grams:
-0.2\t我 爱 中国

\\end\\
";

    #[test]
    fn roundtrip_unigram_bigram_backoff_and_oov() {
        let (bytes, stats) =
            build_lm_from_reader(Cursor::new(SAMPLE_ARPA), &LmBuildOptions::default()).unwrap();
        assert_eq!(stats.unigram_count, 4);
        assert_eq!(stats.bigram_count, 3);
        assert_eq!(stats.trigram_count, 1);
        assert_eq!(stats.skipped_bigrams, 1);
        assert_eq!(stats.hash_collisions, 0);

        let lm = StaticLm::from_bytes(&bytes).unwrap();
        let wo = lm.word_id("我").unwrap();
        let ai = lm.word_id("爱").unwrap();
        let zg = lm.word_id("中国").unwrap();
        let bc = lm.word_id("编程").unwrap();
        assert!(lm.word_id("未知词").is_none());

        // Unigram natural-log conversion.
        assert!((lm.unigram_ln(wo) - (-LN_10)).abs() < 0.002);
        assert!((lm.backoff_ln(wo) - (-0.3 * LN_10)).abs() < 0.002);
        assert!((lm.backoff_ln(bc) - 0.0).abs() < 0.002);

        // Bigram hit: `P(爱 | 我)`.
        let hit = lm.transition_ln(Some(wo), Some(ai), -15.0);
        assert!((hit - (-0.5 * LN_10)).abs() < 0.002);

        // Trigram hit: `P(中国 | 我, 爱) = -0.2 * LN_10`.
        let tri_hit = lm.transition_3_ln(Some(wo), Some(ai), Some(zg), -15.0);
        assert!((tri_hit - (-0.2 * LN_10)).abs() < 0.002);

        // Trigram miss backed off through 2-gram backoff + 1-gram backoff + unigram:
        // `P(编程 | 我, 爱) = bo2(我,爱) + bo1(爱) + uni(编程) = (-0.1 + -0.2 + -3.0) * LN_10`.
        let tri_bo = lm.transition_3_ln(Some(wo), Some(ai), Some(bc), -15.0);
        assert!((tri_bo - (-3.3 * LN_10)).abs() < 0.004);

        // Katz backoff miss: `P(中国 | 我) = backoff(我) + unigram(中国)`.
        let bo = lm.transition_ln(Some(wo), Some(zg), -15.0);
        let expected_bo = (-0.3 + -2.0) * LN_10;
        assert!((bo - expected_bo).abs() < 0.003);

        // OOV fallback: `backoff(我) + fallback_unigram_ln`.
        let oov = lm.transition_ln(Some(wo), None, -14.0);
        assert!((oov - (-0.3 * LN_10 - 14.0)).abs() < 0.003);
    }

    #[test]
    fn prunes_low_probability_bigrams_and_parses_space_separated_arpa() {
        let space_arpa = "\
\\data\\
ngram 1=2
ngram 2=2

\\1-grams:
-1.0 hello -0.2
-2.0 world -0.1

\\2-grams:
-0.5 hello world
-4.0 world hello

\\end\\
";
        let opts = LmBuildOptions {
            min_bigram_ln: Some(-5.0),
        };
        let (bytes, stats) = build_lm_from_reader(Cursor::new(space_arpa), &opts).unwrap();
        assert_eq!(stats.bigram_count, 1);
        assert_eq!(stats.pruned_bigrams, 1);

        let lm = StaticLm::from_bytes(&bytes).unwrap();
        let h = lm.word_id("hello").unwrap();
        let w = lm.word_id("world").unwrap();
        // Kept bigram.
        assert!((lm.transition_ln(Some(h), Some(w), -15.0) - (-0.5 * LN_10)).abs() < 0.002);
        // Pruned bigram falls back to backoff(world) + unigram(hello).
        let expected = (-0.1 + -1.0) * LN_10;
        assert!((lm.transition_ln(Some(w), Some(h), -15.0) - expected).abs() < 0.003);
    }

    #[test]
    fn parses_flexible_whitespace_all_tab_bigrams_and_neg_inf_backoff() {
        let arpa = "\
\\data\\
ngram 1=3
ngram 2=3

\\1-grams:
  -1.0   我   -inf  
-1.5\t爱\t-0.2\t
-2.0\t中国   
   
\\2-grams:
-0.5\t我\t爱\t-0.1  
-0.4\t爱\t中国
-0.6   我    中国   

\\end\\
";
        let (bytes, stats) =
            build_lm_from_reader(Cursor::new(arpa), &LmBuildOptions::default()).unwrap();
        assert_eq!(stats.unigram_count, 3);
        assert_eq!(stats.bigram_count, 3);
        assert_eq!(stats.skipped_bigrams, 0);

        let lm = StaticLm::from_bytes(&bytes).unwrap();
        let wo = lm.word_id("我").unwrap();
        let ai = lm.word_id("爱").unwrap();
        let zg = lm.word_id("中国").unwrap();

        assert!((lm.backoff_ln(wo) - (-32.0)).abs() < 0.002);
        assert!((lm.backoff_ln(ai) - (-0.2 * LN_10)).abs() < 0.002);
        assert!((lm.backoff_ln(zg) - 0.0).abs() < 0.002);
        assert!((lm.transition_ln(Some(wo), Some(ai), -15.0) - (-0.5 * LN_10)).abs() < 0.002);
        assert!((lm.transition_ln(Some(ai), Some(zg), -15.0) - (-0.4 * LN_10)).abs() < 0.002);
        assert!((lm.transition_ln(Some(wo), Some(zg), -15.0) - (-0.6 * LN_10)).abs() < 0.002);
    }

    #[test]
    fn rejects_nan_pos_inf_empty_word_and_clamps_malicious_prealloc_hints() {
        for bad in [
            "\\1-grams:\nNaN\t我\n\\end\\\n",
            "\\1-grams:\ninf\t我\n\\end\\\n",
            "\\1-grams:\n-1.0\t我\tNaN\n\\end\\\n",
            "\\1-grams:\n-1.0\t我\t+inf\n\\end\\\n",
            "\\1-grams:\n-1.0\t\n\\end\\\n",
            "\\1-grams:\n-1.0\t我\n\\2-grams:\nNaN\t我 我\n\\end\\\n",
            "\\1-grams:\n-1.0\t我\n\\2-grams:\ninf\t我 我\n\\end\\\n",
        ] {
            assert!(
                matches!(
                    build_lm_from_reader(Cursor::new(bad), &LmBuildOptions::default()),
                    Err(CompileError::Parse(_))
                ),
                "expected parse error for input: {bad:?}"
            );
        }

        // Malicious huge `\data\` hints must be clamped instead of triggering OOM.
        let malicious_hint = "\
\\data\\
ngram 1=999999999999999999
ngram 2=999999999999999999

\\1-grams:
-1.0\t我

\\2-grams:
-0.5\t我 我

\\end\\
";
        let (_, stats) =
            build_lm_from_reader(Cursor::new(malicious_hint), &LmBuildOptions::default()).unwrap();
        assert_eq!(stats.unigram_count, 1);
        assert_eq!(stats.bigram_count, 1);
    }

    #[test]
    fn rejects_truncated_arpa_missing_end_marker() {
        for truncated in [
            "\\1-grams:\n-1.0\t我\n",
            "\\1-grams:\n-1.0\t我\n\\2-grams:\n-0.5\t我 我\n",
            "\\1-grams:\n-1.0\t我\n\\2-grams:\n-0.5\t我 我\n\\3-grams:\n-0.2\t我 我 我\n",
            "\\1-grams:\n-1.0\t我\n\\2-grams:\n-0.5\t我 我\n\\3-grams:\n-0.2\t我 我 我\n\\4-grams:\n-0.1\t我 我 我 我\n",
        ] {
            assert!(
                matches!(
                    build_lm_from_reader(Cursor::new(truncated), &LmBuildOptions::default()),
                    Err(CompileError::Parse(_))
                ),
                "expected Parse error for truncated ARPA: {truncated:?}"
            );
        }
    }

    #[test]
    fn handles_utf8_bom_extreme_finite_floats_and_malformed_ngrams() {
        // Leading UTF-8 BOM + negative extreme finite float (-2e38) clamps cleanly to -32.0.
        let bom_and_underflow = "\u{feff}\\1-grams:\n-2e38\t我\t-2e38\n\\end\\\n";
        let (bytes, stats) =
            build_lm_from_reader(Cursor::new(bom_and_underflow), &LmBuildOptions::default())
                .unwrap();
        assert_eq!(stats.unigram_count, 1);
        let lm = StaticLm::from_bytes(&bytes).unwrap();
        let wo = lm.word_id("我").unwrap();
        assert!((lm.unigram_ln(wo) - (-32.0)).abs() < 0.002);
        assert!((lm.backoff_ln(wo) - (-32.0)).abs() < 0.002);

        // Positive extreme finite float (+2e38) overflows to Parse error without panicking.
        for overflow in [
            "\\1-grams:\n2e38\t我\n\\end\\\n",
            "\\1-grams:\n-1.0\t我\t2e38\n\\end\\\n",
            "\\1-grams:\n-1.0\t我\n\\2-grams:\n2e38\t我 我\n\\end\\\n",
        ] {
            assert!(
                matches!(
                    build_lm_from_reader(Cursor::new(overflow), &LmBuildOptions::default()),
                    Err(CompileError::Parse(_))
                ),
                "expected overflow Parse error for: {overflow:?}"
            );
        }

        // Malformed 2-gram / 3-gram lines (wrong column counts) return Parse error.
        for malformed in [
            "\\1-grams:\n-1.0\t我\n\\2-grams:\n-0.5\t我\n\\end\\\n",
            "\\1-grams:\n-1.0\t我\n\\2-grams:\n-0.5\t我 我 -0.1 extra\n\\end\\\n",
            "\\1-grams:\n-1.0\t我\n\\2-grams:\n-0.5\t我 我\n\\3-grams:\n-0.2\t我 我\n\\end\\\n",
            "\\1-grams:\n-1.0\t我\n\\2-grams:\n-0.5\t我 我\n\\3-grams:\n-0.2\t我 我 我 -0.1 extra\n\\end\\\n",
        ] {
            assert!(
                matches!(
                    build_lm_from_reader(Cursor::new(malformed), &LmBuildOptions::default()),
                    Err(CompileError::Parse(_))
                ),
                "expected malformed n-gram Parse error for: {malformed:?}"
            );
        }
    }
}
