//! Streaming ARPA 2-gram compiler for `mei_core::lm::StaticLm`.
//!
//! Reads `\1-grams:` and `\2-grams:` from a standard ARPA file, converts log10
//! probabilities/backoffs to natural-log space (`* LN_10`), stops immediately upon
//! reaching `\3-grams:` or `\end\`, and writes a zero-copy `MAGIC_LM` image.

use crate::CompileError;
use mei_core::format::{hash_word, quantize_ln, serialize_image, LmUnigram, MAGIC_LM};
use mei_core::lm::StaticLm;
use std::collections::HashMap;
use std::f32::consts::LN_10;
use std::fs::{self, File};
use std::hash::{BuildHasher, Hasher};
use std::io::{BufRead, BufReader};
use std::path::Path;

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
    pub skipped_bigrams: usize,
    pub pruned_bigrams: usize,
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

/// Compiles a 2-gram `StaticLm` image from a buffered ARPA stream.
pub fn build_lm_from_reader<R: BufRead>(
    mut reader: R,
    opts: &LmBuildOptions,
) -> Result<(Vec<u8>, LmBuildStats), CompileError> {
    let mut line = String::with_capacity(256);
    let mut est_unigrams = 0usize;
    let mut est_bigrams = 0usize;

    // Phase 1: locate `\1-grams:` while optionally reading `\data\` counts for pre-allocation.
    let mut found_unigrams = false;
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        let s = line.trim();
        if s == "\\1-grams:" {
            found_unigrams = true;
            break;
        }
        if let Some(rest) = s.strip_prefix("ngram 1=") {
            if let Ok(n) = rest.trim().parse::<usize>() {
                est_unigrams = n;
            }
        } else if let Some(rest) = s.strip_prefix("ngram 2=")
            && let Ok(n) = rest.trim().parse::<usize>()
        {
            est_bigrams = n;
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

    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        let s = line.trim_end_matches(&['\r', '\n'][..]);
        if s.is_empty() {
            continue;
        }
        if s.starts_with('\\') {
            if s.trim() == "\\2-grams:" {
                reached_bigrams = true;
            }
            break;
        }

        let (prob_s, word, bo_s) = split_unigram_line(s).ok_or_else(|| {
            CompileError::Parse(format!("malformed ARPA 1-gram line: {s:?}"))
        })?;
        let prob_10: f32 = prob_s.parse().map_err(|_| {
            CompileError::Parse(format!("invalid ARPA 1-gram prob: {prob_s:?}"))
        })?;
        if prob_10.is_nan() || prob_10.is_sign_positive() && prob_10.is_infinite() {
            return Err(CompileError::Parse(format!(
                "non-finite ARPA 1-gram prob: {prob_s:?}"
            )));
        }
        let ln_prob = if prob_10.is_infinite() {
            -32.0
        } else {
            prob_10 * LN_10
        };
        let bo_10: f32 = match bo_s {
            Some(bs) => {
                let v: f32 = bs.parse().map_err(|_| {
                    CompileError::Parse(format!("invalid ARPA 1-gram backoff: {bs:?}"))
                })?;
                if !v.is_finite() {
                    return Err(CompileError::Parse(format!(
                        "non-finite ARPA 1-gram backoff: {bs:?}"
                    )));
                }
                v
            }
            None => 0.0,
        };

        let entry = LmUnigram {
            log_prob_q: quantize_ln(ln_prob),
            backoff_q: quantize_ln(bo_10 * LN_10),
        };
        raw_unigrams.push((hash_word(word), word.to_owned(), entry));
    }

    // Sort unigrams by hash (descending prob on collisions so higher-prob word wins)
    // and build temporary `word -> lm_id` table.
    raw_unigrams.sort_unstable_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| b.2.log_prob_q.cmp(&a.2.log_prob_q))
            .then_with(|| a.1.cmp(&b.1))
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

    // Phase 3: stream `\2-grams:` and stop immediately at `\3-grams:` or `\end\`.
    let mut raw_bigrams: Vec<(u64, i16)> = Vec::with_capacity(if reached_bigrams {
        est_bigrams
    } else {
        0
    });
    let mut skipped_bigrams = 0usize;
    let mut pruned_bigrams = 0usize;

    if reached_bigrams {
        let min_bigram_ln = opts.min_bigram_ln;
        loop {
            line.clear();
            if reader.read_line(&mut line)? == 0 {
                break;
            }
            let s = line.trim_end_matches(&['\r', '\n'][..]);
            if s.is_empty() {
                continue;
            }
            if s.starts_with('\\') {
                // Stop immediately at `\3-grams:` or `\end\`.
                break;
            }

            let Some((prob_s, prev, curr)) = split_bigram_line(s) else {
                skipped_bigrams += 1;
                continue;
            };
            let (Some(&prev_id), Some(&curr_id)) = (word_to_id.get(prev), word_to_id.get(curr)) else {
                skipped_bigrams += 1;
                continue;
            };
            let prob_10: f32 = prob_s.parse().map_err(|_| {
                CompileError::Parse(format!("invalid ARPA 2-gram prob: {prob_s:?}"))
            })?;
            if prob_10.is_nan() || (prob_10.is_sign_positive() && prob_10.is_infinite()) {
                return Err(CompileError::Parse(format!(
                    "non-finite ARPA 2-gram prob: {prob_s:?}"
                )));
            }
            let ln_prob = if prob_10.is_infinite() {
                -32.0
            } else {
                prob_10 * LN_10
            };
            if let Some(min_ln) = min_bigram_ln
                && ln_prob < min_ln
            {
                pruned_bigrams += 1;
                continue;
            }

            let key = ((prev_id as u64) << 32) | (curr_id as u64);
            raw_bigrams.push((key, quantize_ln(ln_prob)));
        }
    }

    drop(word_to_id);

    raw_bigrams.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
    let mut bigram_keys: Vec<u64> = Vec::with_capacity(raw_bigrams.len());
    let mut bigram_probs: Vec<i16> = Vec::with_capacity(raw_bigrams.len());
    for (k, p) in raw_bigrams {
        if bigram_keys.last() == Some(&k) {
            continue;
        }
        bigram_keys.push(k);
        bigram_probs.push(p);
    }

    assert_eq!(unigram_hashes.len(), unigram_entries.len());
    assert_eq!(bigram_keys.len(), bigram_probs.len());

    let bytes = serialize_image(
        MAGIC_LM,
        0,
        &[
            bytemuck::cast_slice(&unigram_hashes),
            bytemuck::cast_slice(&unigram_entries),
            bytemuck::cast_slice(&bigram_keys),
            bytemuck::cast_slice(&bigram_probs),
        ],
    );

    // Contract verification against `mei_core::lm::StaticLm`.
    StaticLm::from_bytes(&bytes)?;

    let stats = LmBuildStats {
        unigram_count: unigram_hashes.len(),
        bigram_count: bigram_keys.len(),
        skipped_bigrams,
        pruned_bigrams,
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
    fs::write(out_path, bytes)?;
    Ok(stats)
}

#[inline]
fn split_unigram_line(s: &str) -> Option<(&str, &str, Option<&str>)> {
    if let Some((prob, rest)) = s.split_once('\t') {
        if let Some((word, bo)) = rest.split_once('\t') {
            Some((prob, word, Some(bo)))
        } else {
            Some((prob, rest, None))
        }
    } else {
        let mut it = s.split_ascii_whitespace();
        let prob = it.next()?;
        let word = it.next()?;
        let bo = it.next();
        Some((prob, word, bo))
    }
}

#[inline]
fn split_bigram_line(s: &str) -> Option<(&str, &str, &str)> {
    if let Some((prob, rest)) = s.split_once('\t') {
        let gram = match rest.split_once('\t') {
            Some((g, _)) => g,
            None => rest,
        };
        let (prev, curr) = gram.split_once(' ')?;
        Some((prob, prev, curr))
    } else {
        let mut it = s.split_ascii_whitespace();
        let prob = it.next()?;
        let prev = it.next()?;
        let curr = it.next()?;
        Some((prob, prev, curr))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
}
