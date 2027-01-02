//! Behavioral integration tests for `mei-core` covering decoding, polyphone Bayes
//! correction, fuzzy pinyin, typo repair, mixed ZH-EN code-switching, user memory,
//! and partial-commit sessions — using only public APIs.

use mei_core::decoder::{CandidateKind, DecoderConfig};
use mei_core::dict::{EnDict, ZhDict};
use mei_core::format::{
    en_char_to_bit, hash_word, quantize_ln, serialize_image, EnTrieNode, InitialEntry, LmBigram,
    LmUnigram, Posting, ZhTrieNode, FLAG_LM_CALIBRATED, MAGIC_EN_DICT, MAGIC_LM, MAGIC_ZH_DICT,
};
use mei_core::lm::StaticLm;
use mei_core::memory::{Lang, LearnedSegment, MemoryConfig, UserMemory};
use mei_core::session::{utf16_len, Engine, InputMode, Session};
use mei_core::syllable::{pack_syllable_initials, parse_pinyin_sequence, FuzzyFlags, SyllableId, SyllableRange};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write;

/// Minimal test builder for `ZhDict` images so `mei-core` tests remain self-contained.
fn build_test_zh_dict(entries: &[(&str, &str, f32)]) -> ZhDict {
    build_test_zh_dict_with_flags(entries, 0)
}

fn build_test_zh_dict_with_flags(entries: &[(&str, &str, f32)], flags: u32) -> ZhDict {
    #[derive(Default)]
    struct Node {
        children: BTreeMap<u16, usize>,
        postings: Vec<(String, f32)>,
    }
    let mut arena = vec![Node::default()];
    let mut initial_map: BTreeMap<u64, Vec<(String, f32)>> = BTreeMap::new();

    for &(word, py, ln_p) in entries {
        let syls = parse_pinyin_sequence(py).expect("valid test pinyin");
        let mut cur = 0usize;
        for &s in &syls {
            let next = if let Some(&c) = arena[cur].children.get(&s.0) {
                c
            } else {
                let id = arena.len();
                arena.push(Node::default());
                arena[cur].children.insert(s.0, id);
                id
            };
            cur = next;
        }
        arena[cur].postings.push((word.to_string(), ln_p));
        if (2..=8).contains(&syls.len())
            && let Some(key) = pack_syllable_initials(&syls)
        {
            initial_map.entry(key).or_default().push((word.to_string(), ln_p));
        }
    }

    // BFS layout.
    let mut bfs_order = vec![(0usize, 0u16)];

    let mut nodes: Vec<ZhTrieNode> = Vec::new();
    let mut postings: Vec<Posting> = Vec::new();
    let mut strings: Vec<u8> = Vec::new();
    let mut str_cache: HashMap<String, (u32, u16)> = HashMap::new();

    let mut intern = |w: &str| -> (u32, u16) {
        if let Some(&v) = str_cache.get(w) {
            return v;
        }
        let off = strings.len() as u32;
        let len = w.len() as u16;
        strings.extend_from_slice(w.as_bytes());
        str_cache.insert(w.to_string(), (off, len));
        (off, len)
    };

    let mut child_ranges: Vec<(u32, u16)> = Vec::new();
    let mut head = 0usize;
    while head < bfs_order.len() {
        let (arena_id, _) = bfs_order[head];
        head += 1;
        let start = bfs_order.len() as u32;
        let count = arena[arena_id].children.len() as u16;
        for (&syl, &child_arena) in &arena[arena_id].children {
            bfs_order.push((child_arena, syl));
        }
        child_ranges.push((start, count));
    }

    for (i, &(arena_id, syl)) in bfs_order.iter().enumerate() {
        let mut ps = arena[arena_id].postings.clone();
        ps.sort_by(|a, b| b.1.total_cmp(&a.1));
        let p_off = postings.len() as u32;
        let p_len = ps.len() as u16;
        for (w, lp) in ps {
            let (str_off, str_len) = intern(&w);
            postings.push(Posting {
                str_off,
                str_len,
                log_prob_q: quantize_ln(lp),
            });
        }
        let (children_off, children_len) = child_ranges[i];
        nodes.push(ZhTrieNode {
            syllable_id: syl,
            postings_len: p_len,
            children_len,
            _pad: 0,
            children_off,
            postings_off: p_off,
        });
    }

    let mut initials: Vec<InitialEntry> = Vec::new();
    let mut init_postings: Vec<Posting> = Vec::new();
    for (key, mut ps) in initial_map {
        ps.sort_by(|a, b| b.1.total_cmp(&a.1));
        let p_off = init_postings.len() as u32;
        let p_len = ps.len() as u16;
        for (w, lp) in ps {
            let (str_off, str_len) = intern(&w);
            init_postings.push(Posting {
                str_off,
                str_len,
                log_prob_q: quantize_ln(lp),
            });
        }
        initials.push(InitialEntry {
            key,
            postings_off: p_off,
            postings_len: p_len,
            _pad: 0,
        });
    }

    let bytes = serialize_image(
        MAGIC_ZH_DICT,
        flags,
        &[
            bytemuck::cast_slice(&nodes),
            bytemuck::cast_slice(&postings),
            &strings,
            bytemuck::cast_slice(&initials),
            bytemuck::cast_slice(&init_postings),
        ],
    );
    ZhDict::from_bytes(&bytes).unwrap()
}

fn build_test_en_dict(entries: &[(&str, f32)]) -> EnDict {
    #[derive(Default)]
    struct Node {
        children: BTreeMap<u32, usize>,
        postings: Vec<(String, f32)>,
    }
    let mut arena = vec![Node::default()];
    for &(word, ln_p) in entries {
        let mut cur = 0usize;
        for &b in word.as_bytes() {
            let bit = en_char_to_bit(b).expect("valid en char");
            let next = if let Some(&c) = arena[cur].children.get(&bit) {
                c
            } else {
                let id = arena.len();
                arena.push(Node::default());
                arena[cur].children.insert(bit, id);
                id
            };
            cur = next;
        }
        arena[cur].postings.push((word.to_string(), ln_p));
    }

    let mut bfs_order = vec![0usize];
    let mut child_info: Vec<(u64, u32)> = Vec::new();
    let mut head = 0usize;
    while head < bfs_order.len() {
        let arena_id = bfs_order[head];
        head += 1;
        let start = bfs_order.len() as u32;
        let mut bm = 0u64;
        for (&bit, &child_arena) in &arena[arena_id].children {
            bm |= 1u64 << bit;
            bfs_order.push(child_arena);
        }
        child_info.push((bm, start));
    }

    let mut nodes = Vec::new();
    let mut postings = Vec::new();
    let mut strings = Vec::new();
    for (i, &arena_id) in bfs_order.iter().enumerate() {
        let mut ps = arena[arena_id].postings.clone();
        ps.sort_by(|a, b| b.1.total_cmp(&a.1));
        let p_off = postings.len() as u32;
        let p_len = ps.len() as u16;
        for (w, lp) in ps {
            let str_off = strings.len() as u32;
            let str_len = w.len() as u16;
            strings.extend_from_slice(w.as_bytes());
            postings.push(Posting {
                str_off,
                str_len,
                log_prob_q: quantize_ln(lp),
            });
        }
        let (child_bitmap, children_off) = child_info[i];
        nodes.push(EnTrieNode {
            child_bitmap,
            children_off,
            postings_off: p_off,
            postings_len: p_len,
            _pad: 0,
            _pad2: 0,
        });
    }

    let bytes = serialize_image(
        MAGIC_EN_DICT,
        0,
        &[
            bytemuck::cast_slice(&nodes),
            bytemuck::cast_slice(&postings),
            &strings,
        ],
    );
    EnDict::from_bytes(&bytes).unwrap()
}

fn build_test_lm(unigrams: &[(&str, f32, f32)], bigrams: &[(&str, &str, f32)]) -> StaticLm {
    let bi_with_bo: Vec<(&str, &str, f32, f32)> =
        bigrams.iter().map(|&(w1, w2, lp)| (w1, w2, lp, 0.0)).collect();
    build_test_lm_3(unigrams, &bi_with_bo, &[])
}

fn build_test_lm_3(
    unigrams: &[(&str, f32, f32)],
    bigrams: &[(&str, &str, f32, f32)],
    trigrams: &[(&str, &str, &str, f32)],
) -> StaticLm {
    let mut u_list: Vec<(u64, &str, LmUnigram)> = unigrams
        .iter()
        .map(|&(w, lp, bo)| {
            (
                hash_word(w),
                w,
                LmUnigram {
                    log_prob_q: quantize_ln(lp),
                    backoff_q: quantize_ln(bo),
                },
            )
        })
        .collect();
    u_list.sort_by_key(|x| x.0);
    let mut id_map: HashMap<&str, u32> = HashMap::new();
    let mut u_hashes = Vec::new();
    let mut u_entries = Vec::new();
    for (i, (h, w, e)) in u_list.into_iter().enumerate() {
        id_map.insert(w, i as u32);
        u_hashes.push(h);
        u_entries.push(e);
    }

    let mut b_list: Vec<(u64, LmBigram)> = bigrams
        .iter()
        .map(|&(w1, w2, lp, bo)| {
            let k = ((id_map[w1] as u64) << 32) | (id_map[w2] as u64);
            (
                k,
                LmBigram {
                    log_prob_q: quantize_ln(lp),
                    backoff_q: quantize_ln(bo),
                },
            )
        })
        .collect();
    b_list.sort_by_key(|x| x.0);
    let b_keys: Vec<u64> = b_list.iter().map(|x| x.0).collect();
    let b_entries: Vec<LmBigram> = b_list.iter().map(|x| x.1).collect();

    let mut t_list: Vec<(u64, i16)> = trigrams
        .iter()
        .map(|&(w0, w1, w2, lp)| {
            let bg_key = ((id_map[w0] as u64) << 32) | (id_map[w1] as u64);
            let bg_id = b_keys.binary_search(&bg_key).expect("trigram prefix bigram must exist");
            let tk = ((bg_id as u64) << 32) | (id_map[w2] as u64);
            (tk, quantize_ln(lp))
        })
        .collect();
    t_list.sort_by_key(|x| x.0);
    let t_keys: Vec<u64> = t_list.iter().map(|x| x.0).collect();
    let t_probs: Vec<i16> = t_list.iter().map(|x| x.1).collect();

    let bytes = serialize_image(
        MAGIC_LM,
        0,
        &[
            bytemuck::cast_slice(&u_hashes),
            bytemuck::cast_slice(&u_entries),
            bytemuck::cast_slice(&b_keys),
            bytemuck::cast_slice(&b_entries),
            bytemuck::cast_slice(&t_keys),
            bytemuck::cast_slice(&t_probs),
        ],
    );
    StaticLm::from_bytes(&bytes).unwrap()
}

fn make_fixture_engine() -> Engine {
    let zh = build_test_zh_dict(&[
        ("用", "yong", -6.0),
        ("写", "xie", -6.2),
        ("一个", "yi ge", -5.2),
        ("输入法", "shu ru fa", -6.5),
        ("我", "wo", -4.2),
        ("没事", "mei shi", -6.8),
        ("中国", "zhong guo", -5.0),
        ("人民", "ren min", -5.8),
        ("中国人民", "zhong guo ren min", -6.0),
        ("银行", "yin hang", -6.2),
        ("隐形", "yin xing", -7.5),
        ("的", "de", -3.1),
        ("的", "di", -12.5),
        ("地", "di", -5.4),
        ("第", "di", -5.6),
        ("西安", "xi an", -6.5),
        ("先", "xian", -6.0),
        ("水果", "shui guo", -6.6),
        ("学", "xue", -6.2),
        ("语言", "yu yan", -6.5),
        ("支持", "zhi chi", -5.8),
        ("编码", "bian ma", -7.0),
        ("升级到", "sheng ji dao", -7.5),
    ]);
    let en = build_test_en_dict(&[
        ("Rust", -7.0),
        ("me", -6.5),
        ("is", -6.2),
        ("hi", -7.2),
        ("win", -7.5),
        ("UTF-8", -7.5),
        ("interface", -7.2),
    ]);
    let lm = build_test_lm(
        &[
            ("用", -6.0, -0.5),
            ("写", -6.2, -0.5),
            ("一个", -5.2, -0.4),
            ("输入法", -6.5, -0.3),
            ("我", -4.2, -0.6),
            ("没事", -6.8, -0.3),
            ("的", -3.1, -0.7),
            ("地", -5.4, -0.4),
        ],
        &[
            ("我", "没事", -4.0),
            ("写", "一个", -3.5),
            ("一个", "输入法", -5.0),
        ],
    );
    Engine::new(
        zh,
        Some(en),
        Some(lm),
        UserMemory::in_memory(MemoryConfig::default()),
        DecoderConfig::default(),
    )
}

#[test]
fn mixed_zh_en_decodes_and_guards_pure_chinese() {
    let engine = make_fixture_engine();

    // Mixed ZH-EN sentence decodes cleanly without inserting spurious spaces.
    let res = engine.decode_raw("yongrustxieyigeshurufa", None);
    assert_eq!(res.candidates[0].text, "用Rust写一个输入法");

    // Pure Chinese must NOT be fragmented by short English words ("me", "is", "hi").
    let guard = engine.decode_raw("womeishi", None);
    assert_eq!(guard.candidates[0].text, "我没事");

    // Explicit uppercase TitleCase ("Go") + digit/symbol anchored ("win11", "utf-8").
    assert_eq!(engine.decode_raw("xueGoyuyan", None).candidates[0].text, "学Go语言");
    assert_eq!(engine.decode_raw("shengjidaowin11", None).candidates[0].text, "升级到win11");
    assert_eq!(engine.decode_raw("zhichiutf-8bianma", None).candidates[0].text, "支持UTF-8编码");
}

#[test]
fn polyphone_bayes_correction_and_separator_work() {
    let engine = make_fixture_engine();

    // Rare reading `的 di` must NOT beat `地 di` despite `的` having huge LM unigram.
    let di = engine.decode_raw("di", None);
    assert_eq!(di.candidates[0].text, "地");

    // Polyphone词 binding: `yinxing` must never match `银行`.
    let yx = engine.decode_raw("yinxing", None);
    assert_eq!(yx.candidates[0].text, "隐形");

    // Apostrophe forces boundary.
    assert_eq!(engine.decode_raw("xi'an", None).candidates[0].text, "西安");
    assert_eq!(engine.decode_raw("xian", None).candidates[0].text, "先");
}

#[test]
fn fuzzy_typo_and_jianpin_work() {
    let mut engine = make_fixture_engine();

    // Typo repair: `zhognguo` -> 中国, `shiuguo` -> 水果, `zhonggguo` -> 中国.
    assert_eq!(engine.decode_raw("zhognguo", None).candidates[0].text, "中国");
    assert_eq!(engine.decode_raw("shiuguo", None).candidates[0].text, "水果");
    assert_eq!(engine.decode_raw("zhonggguo", None).candidates[0].text, "中国");

    // Pure jianpin shortcut & mixed jianpin.
    assert_eq!(engine.decode_raw("zgrm", None).candidates[0].text, "中国人民");
    assert_eq!(engine.decode_raw("zhgrm", None).candidates[0].text, "中国人民");
    assert_eq!(engine.decode_raw("zgrenmin", None).candidates[0].text, "中国人民");

    // Fuzzy pinyin when enabled.
    engine.set_fuzzy(FuzzyFlags::COMMON);
    assert_eq!(engine.decode_raw("zongguo", None).candidates[0].text, "中国");
}

#[test]
fn session_partial_commit_learns_and_forgets() {
    let mut engine = make_fixture_engine();
    let mut session = Session::new(7);

    // Partial commit: select "中国", then "人民" -> auto-commits "中国人民".
    for c in "zhongguorenmin".chars() {
        session.push_char(c, &engine);
    }
    let idx_zg = session.candidates().iter().position(|c| c.text == "中国").unwrap();
    assert!(session.select_global(idx_zg, &mut engine).is_none());
    assert_eq!(session.remaining_input(), "renmin");
    let committed = session.select_highlighted(&mut engine).unwrap();
    assert_eq!(committed, "中国人民");

    // Tombstone forget demotes "隐形".
    engine.forget_word("隐形");
    let yx_after = engine.decode_raw("yinxing", None);
    assert_ne!(yx_after.candidates[0].text, "隐形");
}

#[test]
fn handles_long_multibyte_utf8_trailing_apostrophes_and_pagination() {
    // B1: >128-byte UTF-8 input must clamp cleanly without panic.
    let engine = make_fixture_engine();
    let long_utf8 = "中".repeat(60); // 180 bytes, byte 128 is mid-char
    let _ = engine.decode_raw(&long_utf8, None);

    // M3: Trailing apostrophe and double apostrophe must not let RawAscii hijack Rank 1.
    assert_eq!(engine.decode_raw("zhongguo'", None).candidates[0].text, "中国");
    assert_eq!(engine.decode_raw("xi''an", None).candidates[0].text, "西安");

    // M2: Single syllable with >8 homophones must expose all entries for pagination.
    let homophones: Vec<(&str, &str, f32)> = [
        "一", "以", "已", "意", "衣", "亿", "易", "依", "医", "义", "议", "异",
    ]
    .iter()
    .enumerate()
    .map(|(i, &ch)| (ch, "yi", -4.0 - 0.3 * i as f32))
    .collect();
    let dict = build_test_zh_dict(&homophones);
    let eng2 = Engine::new(
        dict,
        None,
        None,
        UserMemory::in_memory(MemoryConfig::default()),
        DecoderConfig::default(),
    );
    let res = eng2.decode_raw("yi", None);
    let texts: Vec<&str> = res.candidates.iter().map(|c| c.text.as_str()).collect();
    assert!(texts.contains(&"医") && texts.contains(&"议") && texts.contains(&"异"));
}

#[test]
fn backspace_unlocks_multi_segment_step_and_forget_uses_raw_key() {
    let mut engine = make_fixture_engine();
    let mut session = Session::new(7);

    // Trailing '!' leaves a 3-segment partial sentence ("用Rust写", 11/12 bytes) so
    // selecting it locks a genuine 2+ segment step that Backspace must unlock in one shot.
    for c in "yongrustxie!".chars() {
        session.push_char(c, &engine);
    }
    let idx_multi = session
        .candidates()
        .iter()
        .position(|c| c.text == "用Rust写")
        .expect("multi-segment partial sentence must exist");
    assert!(session.candidates()[idx_multi].segments.len() >= 2);
    assert!(session.select_global(idx_multi, &mut engine).is_none());
    assert_eq!(session.locked_text(), "用Rust写");
    assert_eq!(session.remaining_input(), "!");

    session.backspace(&engine);
    assert_eq!(session.remaining_input(), "yongrustxie!");
    assert_eq!(session.locked_text(), "");

    // Multi-segment sentence cannot be tombstoned directly (returns None);
    // single-word candidate CAN be forgotten using its raw key.
    session.clear();
    for c in "yongrustxie".chars() {
        session.push_char(c, &engine);
    }
    assert!(session.candidates()[0].segments.len() >= 2);
    assert!(session.forget_highlighted(&mut engine).is_none());

    session.clear();
    for c in "yinxing".chars() {
        session.push_char(c, &engine);
    }
    assert_eq!(session.forget_highlighted(&mut engine).as_deref(), Some("隐形"));
    assert_ne!(session.candidates()[0].text, "隐形");
}

#[test]
fn wal_replay_forgets_prior_entries_and_rejects_corrupt_images() {
    // B3: WAL replay of `"D"` must clear earlier `"U"` and `"B"` entries without compacting first.
    let dir = std::env::temp_dir().join(format!("mei_wal_replay_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let wal = dir.join("user.wal");
    let syls = parse_pinyin_sequence("mei shu").unwrap();
    {
        let mut mem = UserMemory::open(&wal, MemoryConfig::default()).unwrap();
        mem.learn_commit(
            None,
            &[
                mei_core::memory::LearnedSegment {
                    word: "梅数".into(),
                    lang: mei_core::memory::Lang::Zh,
                    syllables: syls.clone(),
                },
                mei_core::memory::LearnedSegment {
                    word: "引擎".into(),
                    lang: mei_core::memory::Lang::Zh,
                    syllables: parse_pinyin_sequence("yin qing").unwrap(),
                },
            ],
            false,
        );
        mem.forget_word("梅数");
        // Intentionally do NOT call `compact()` before reopening.
    }
    let reopened = UserMemory::open(&wal, MemoryConfig::default()).unwrap();
    assert!(reopened.is_tombstoned("梅数"));
    assert_eq!(reopened.zh_unigram_count(&syls, "梅数"), 0.0);
    assert_eq!(reopened.bigram_count_for("梅数", "引擎"), 0.0);
    let _ = std::fs::remove_dir_all(&dir);

    // B4: Empty SyllableRange must not panic in `len()` or `find_children_range()`.
    let empty_range = SyllableRange {
        lo: SyllableId(10),
        hi: SyllableId(5),
    };
    assert!(empty_range.is_empty());
    assert_eq!(empty_range.len(), 0);
    let dict = build_test_zh_dict(&[("中", "zhong", -5.0)]);
    assert_eq!(dict.find_children_range(0, empty_range), (0, 0));

    // B4: Corrupt ZhDict with invalid syllable_id (999) must be rejected at load time.
    let bad_nodes = [
        ZhTrieNode {
            syllable_id: 0,
            postings_len: 0,
            children_len: 1,
            _pad: 0,
            children_off: 1,
            postings_off: 0,
        },
        ZhTrieNode {
            syllable_id: 999,
            postings_len: 0,
            children_len: 0,
            _pad: 0,
            children_off: 0,
            postings_off: 0,
        },
    ];
    let bad_bytes = serialize_image(
        MAGIC_ZH_DICT,
        0,
        &[bytemuck::cast_slice(&bad_nodes), &[], &[], &[], &[]],
    );
    assert!(ZhDict::from_bytes(&bad_bytes).is_err());
}

#[test]
fn lm_oov_word_never_inverts_higher_frequency_word_at_lm_unk_floor() {
    // Models the exact `要的` (high dict freq, sub-segmented to `<unk>` floor in ARPA)
    // vs `药的` (lower dict freq, completely OOV in ARPA) monotonicity invariant.
    let zh = build_test_zh_dict(&[
        ("要的", "yao de", -8.08),
        ("药的", "yao de", -9.68),
        ("腰的", "yao de", -11.31),
    ]);
    let lm = build_test_lm(
        &[
            ("<unk>", -14.44, 0.0),
            ("要的", -14.42, 0.0),
        ],
        &[],
    );
    let engine = Engine::new(
        zh,
        None,
        Some(lm),
        UserMemory::in_memory(MemoryConfig::default()),
        DecoderConfig::default(),
    );
    let res = engine.decode_raw("yaode", None);
    let texts: Vec<&str> = res.candidates.iter().take(3).map(|c| c.text.as_str()).collect();
    assert_eq!(texts, vec!["要的", "药的", "腰的"]);
}

#[test]
fn atomic_mixed_words_keep_intact_and_dedup_by_text() {
    let zh = build_test_zh_dict(&[
        ("B站", "bi zhan", -5.2),
        ("U盘", "you pan", -5.4),
        ("去", "qu", -4.8),
        ("看", "kan", -4.9),
        ("实施", "shi shi", -5.0),
        ("事实", "shi shi", -4.8),
        ("是", "shi", -4.2),
        ("时", "shi", -4.5),
    ]);
    let engine = Engine::new(
        zh,
        None,
        None,
        UserMemory::in_memory(MemoryConfig::default()),
        DecoderConfig::default(),
    );

    // Atomic mixed-script entries stay intact with no spaces inserted.
    assert_eq!(engine.decode_raw("bizhan", None).candidates[0].text, "B站");
    assert_eq!(engine.decode_raw("youpan", None).candidates[0].text, "U盘");
    assert_eq!(engine.decode_raw("qubizhankan", None).candidates[0].text, "去B站看");

    // Candidate dedup by `text` prevents duplicate "实施" (full 6/6 vs partial 4/6 jianpin).
    let res = engine.decode_raw("shishi", None);
    let mut seen = HashSet::new();
    for c in &res.candidates {
        assert!(seen.insert(c.text.as_str()), "duplicate candidate text: {}", c.text);
    }
    let shishi = res.candidates.iter().find(|c| c.text == "实施").unwrap();
    assert_eq!(shishi.consumed_bytes, 6);

    // Single-syllable single Chinese characters consistently have `CandidateKind::SingleChar`.
    let shi = engine.decode_raw("shi", None);
    assert_eq!(shi.candidates[0].text, "是");
    assert_eq!(shi.candidates[0].kind, CandidateKind::SingleChar);
    assert_eq!(shi.candidates[1].text, "时");
    assert_eq!(shi.candidates[1].kind, CandidateKind::SingleChar);
}

#[test]
fn multi_syllable_homophones_paginate_with_unified_scoring_and_tombstones() {
    let homophones: Vec<(&str, &str, f32)> = [
        "事实", "实施", "实时", "时事", "师事", "视事", "实事", "世事", "逝世", "史诗", "石狮",
        "失实",
    ]
    .iter()
    .enumerate()
    .map(|(i, &w)| (w, "shi shi", -4.5 - 0.25 * i as f32))
    .chain(
        ["一", "以", "已", "意", "衣", "亿", "易", "依", "医", "义", "议", "异"]
            .iter()
            .enumerate()
            .map(|(i, &ch)| (ch, "yi", -4.0 - 0.25 * i as f32)),
    )
    .collect();
    let zh = build_test_zh_dict(&homophones);
    let lm = build_test_lm(
        &[
            ("伟人", -6.0, -0.4),
            ("事实", -4.5, -0.3),
            ("实施", -4.75, -0.3),
            ("逝世", -6.5, -0.3),
        ],
        &[("伟人", "逝世", -1.5)],
    );
    let mut engine = Engine::new(
        zh,
        None,
        Some(lm),
        UserMemory::in_memory(MemoryConfig::default()),
        DecoderConfig::default(),
    );

    // Multi-syllable words beyond `node_posting_limit = 8` must be reachable via paging.
    let res = engine.decode_raw("shishi", None);
    let texts: Vec<&str> = res.candidates.iter().map(|c| c.text.as_str()).collect();
    assert!(texts.contains(&"逝世") && texts.contains(&"史诗") && texts.contains(&"石狮"));

    // Supplemental candidates use unified `eval_step_scores` (respecting `prev_context` 2-gram).
    let with_ctx = engine.decode_raw("shishi", Some(("伟人", Lang::Zh)));
    let pos_shishi = with_ctx
        .candidates
        .iter()
        .position(|c| c.text == "逝世")
        .unwrap();
    let pos_shishi2 = with_ctx
        .candidates
        .iter()
        .position(|c| c.text == "实施")
        .unwrap();
    assert!(
        pos_shishi < pos_shishi2,
        "context-boosted supplemental word '逝世' should outrank '实施'"
    );

    // Multi-char tombstone hides supplemental word completely; single-char tombstone demotes
    // behind non-tombstoned homophones while staying reachable.
    engine.forget_word("史诗");
    let after_forget_multi = engine.decode_raw("shishi", None);
    assert!(!after_forget_multi.candidates.iter().any(|c| c.text == "史诗"));

    engine.forget_word("一");
    let yi_after = engine.decode_raw("yi", None);
    let pos_yi = yi_after.candidates.iter().position(|c| c.text == "一").unwrap();
    let pos_yi_rare = yi_after.candidates.iter().position(|c| c.text == "异").unwrap();
    assert!(pos_yi > pos_yi_rare, "tombstoned single char must demote below non-tombstoned chars");
}

#[test]
fn select_in_page_bounds_and_commit_raw_pinyin_guard() {
    let mut engine = make_fixture_engine();
    let mut session = Session::new(2);

    // Out-of-page index (`>= page_size`) must return None without mutating session,
    // even when a second page of candidates exists (`candidates.len() >= 3 > page_size`).
    for c in "zhongguorenmin".chars() {
        session.push_char(c, &engine);
    }
    assert!(session.candidates().len() > session.page_size());
    assert!(session.select_in_page(2, &mut engine).is_none());
    assert!(session.select_in_page(5, &mut engine).is_none());
    assert_eq!(session.remaining_input(), "zhongguorenmin");
    assert_eq!(session.page(), 0);

    // Accidental Enter on pure lowercase valid pinyin must NOT pollute English UserMemory.
    session.clear();
    for c in "woshishui".chars() {
        session.push_char(c, &engine);
    }
    assert_eq!(session.commit_raw(&mut engine).as_deref(), Some("woshishui"));
    assert_eq!(engine.memory().en_word_count(), 0);

    // Selecting the RawAscii candidate (Space / punctuation / click) obeys the same guard.
    for c in "woshishui".chars() {
        session.push_char(c, &engine);
    }
    let raw_idx = session
        .candidates()
        .iter()
        .position(|c| c.kind == CandidateKind::RawAscii)
        .expect("raw candidate must be present");
    assert_eq!(
        session.select_global(raw_idx, &mut engine).as_deref(),
        Some("woshishui")
    );
    assert_eq!(engine.memory().en_word_count(), 0);

    // Pure digits must NOT be learned as English either.
    for c in "12345".chars() {
        session.push_char(c, &engine);
    }
    assert_eq!(session.commit_raw(&mut engine).as_deref(), Some("12345"));
    assert_eq!(engine.memory().en_word_count(), 0);

    // `commit_raw_without_learning` commits verbatim without touching UserMemory.
    for c in "tokio".chars() {
        session.push_char(c, &engine);
    }
    assert_eq!(
        session.commit_raw_without_learning(&mut engine).as_deref(),
        Some("tokio")
    );
    assert_eq!(engine.memory().en_unigram_count("tokio"), 0.0);

    // Real non-pinyin English words ("daachorse") and contractions ("don't") ARE learned.
    for c in "daachorse".chars() {
        session.push_char(c, &engine);
    }
    assert_eq!(session.commit_raw(&mut engine).as_deref(), Some("daachorse"));
    assert!(engine.memory().en_unigram_count("daachorse") > 0.5);
    assert_eq!(
        engine.decode_raw("yongdaachorse", None).candidates[0].text,
        "用daachorse"
    );

    for c in "don't".chars() {
        session.push_char(c, &engine);
    }
    assert_eq!(session.commit_raw(&mut engine).as_deref(), Some("don't"));
    assert!(engine.memory().en_unigram_count("don't") > 0.5);
}

#[test]
fn wal_recovers_truncated_tail_and_replays_jianpin_tombstone_clear() {
    let dir = std::env::temp_dir().join(format!("mei_wal_crash_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let wal = dir.join("user.wal");
    let syls = parse_pinyin_sequence("mei shu").unwrap();

    {
        let mut mem = UserMemory::open(&wal, MemoryConfig::default()).unwrap();
        mem.learn_commit(
            None,
            &[LearnedSegment {
                word: "梅数".into(),
                lang: Lang::Zh,
                syllables: syls.clone(),
            }],
            false,
        );
        mem.forget_word("坏词");
        assert!(mem.is_tombstoned("坏词"));
        // Committing a jianpin shortcut (`syllables: []`) clears tombstone and logs "C".
        mem.learn_commit(
            None,
            &[LearnedSegment {
                word: "坏词".into(),
                lang: Lang::Zh,
                syllables: Vec::new(),
            }],
            false,
        );
        assert!(!mem.is_tombstoned("坏词"));
    }

    // Append empty-word malformed lines and an incomplete invalid UTF-8 tail (power loss).
    {
        let mut f = std::fs::OpenOptions::new().append(true).open(&wal).unwrap();
        f.write_all(b"U\t99\tZ\tzhong\t\t1.0\n").unwrap();
        f.write_all(b"B\t99\t\t\xe4\xb8\xad\t1.0\n").unwrap();
        f.write_all(b"U\t100\tZ\tzhong\t\xe4\xb8").unwrap();
    }

    let mut reopened = UserMemory::open(&wal, MemoryConfig::default()).unwrap();
    assert!(reopened.zh_unigram_count(&syls, "梅数") > 0.5);
    assert!(!reopened.is_tombstoned("坏词"));
    assert_eq!(reopened.zh_word_count(), 1);
    assert_eq!(reopened.bigram_count(), 0);

    reopened.compact().unwrap();
    let entries: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(entries.len(), 1, "compact must not leave stray temp files");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn wal_torn_tail_on_utf8_boundary_is_ignored_and_failed_appends_are_retried() {
    let dir = std::env::temp_dir().join(format!("mei_wal_torn_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let wal = dir.join("user.wal");
    let shuru = parse_pinyin_sequence("shu ru").unwrap();
    let ceshi = parse_pinyin_sequence("ce shi").unwrap();
    let learn = |mem: &mut UserMemory, word: &str, syls: &[SyllableId]| {
        mem.learn_commit(
            None,
            &[LearnedSegment {
                word: word.into(),
                lang: Lang::Zh,
                syllables: syls.to_vec(),
            }],
            false,
        );
    };

    // `D\t3\t输入法` torn after `输入` (valid UTF-8, no trailing `\n`): power loss mid-append.
    std::fs::write(
        &wal,
        "S\t0\nU\t1\tZ\tshu ru\t输入\t1.0\nD\t3\t输入".as_bytes(),
    )
    .unwrap();
    {
        let mut mem = UserMemory::open(&wal, MemoryConfig::default()).unwrap();
        assert!(!mem.is_tombstoned("输入"), "torn record must not forget another word");
        assert!(mem.zh_unigram_count(&shuru, "输入") > 0.5);
        learn(&mut mem, "测试", &ceshi);
    }
    let reopened = UserMemory::open(&wal, MemoryConfig::default()).unwrap();
    assert!(!reopened.is_tombstoned("输入"));
    assert!(
        reopened.zh_unigram_count(&ceshi, "测试") > 0.5,
        "record appended after a torn tail must stay readable"
    );
    drop(reopened);

    // A failed append (read-only WAL) keeps confirmed commits queued until the next flush.
    let mut mem = UserMemory::open(&wal, MemoryConfig::default()).unwrap();
    let set_readonly = |ro: bool| {
        let mut perms = std::fs::metadata(&wal).unwrap().permissions();
        perms.set_readonly(ro);
        std::fs::set_permissions(&wal, perms).unwrap();
    };
    set_readonly(true);
    learn(&mut mem, "词一", &parse_pinyin_sequence("ci yi").unwrap());
    assert!(mem.flush().is_err());
    learn(&mut mem, "词二", &parse_pinyin_sequence("ci er").unwrap());
    set_readonly(false);
    mem.flush().unwrap();
    drop(mem);

    let final_mem = UserMemory::open(&wal, MemoryConfig::default()).unwrap();
    assert!(final_mem.zh_unigram_count(&parse_pinyin_sequence("ci yi").unwrap(), "词一") > 0.5);
    assert!(final_mem.zh_unigram_count(&parse_pinyin_sequence("ci er").unwrap(), "词二") > 0.5);
    assert!(final_mem.zh_unigram_count(&ceshi, "测试") > 0.5);
    drop(final_mem);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn corrupt_images_rejected_for_zh_en_and_lm() {
    // ZhDict: cycle / non-forward child pointer rejected.
    let zh_cycle_nodes = [
        ZhTrieNode {
            syllable_id: 0,
            postings_len: 0,
            children_len: 1,
            _pad: 0,
            children_off: 1,
            postings_off: 0,
        },
        ZhTrieNode {
            syllable_id: 1,
            postings_len: 0,
            children_len: 1,
            _pad: 0,
            children_off: 0,
            postings_off: 0,
        },
    ];
    let zh_cycle = serialize_image(
        MAGIC_ZH_DICT,
        0,
        &[bytemuck::cast_slice(&zh_cycle_nodes), &[], &[], &[], &[]],
    );
    assert!(ZhDict::from_bytes(&zh_cycle).is_err());

    // ZhDict: empty posting string (`str_len == 0`) rejected.
    let zh_root_post = [ZhTrieNode {
        syllable_id: 0,
        postings_len: 1,
        children_len: 0,
        _pad: 0,
        children_off: 0,
        postings_off: 0,
    }];
    let empty_posting = [Posting {
        str_off: 0,
        str_len: 0,
        log_prob_q: quantize_ln(-5.0),
    }];
    let zh_empty_str = serialize_image(
        MAGIC_ZH_DICT,
        0,
        &[
            bytemuck::cast_slice(&zh_root_post),
            bytemuck::cast_slice(&empty_posting),
            b"abc",
            &[],
            &[],
        ],
    );
    assert!(ZhDict::from_bytes(&zh_empty_str).is_err());

    // EnDict: dirty high bits in `child_bitmap` (>= bit 42) rejected.
    let en_dirty_bm = [
        EnTrieNode {
            child_bitmap: 1u64 << 42,
            children_off: 1,
            postings_off: 0,
            postings_len: 0,
            _pad: 0,
            _pad2: 0,
        },
        EnTrieNode {
            child_bitmap: 0,
            children_off: 0,
            postings_off: 0,
            postings_len: 0,
            _pad: 0,
            _pad2: 0,
        },
    ];
    let en_dirty_bytes = serialize_image(
        MAGIC_EN_DICT,
        0,
        &[bytemuck::cast_slice(&en_dirty_bm), &[], &[]],
    );
    assert!(EnDict::from_bytes(&en_dirty_bytes).is_err());

    // EnDict: cycle (`children_off <= idx`) rejected.
    let en_cycle = [EnTrieNode {
        child_bitmap: 1u64,
        children_off: 0,
        postings_off: 0,
        postings_len: 0,
        _pad: 0,
        _pad2: 0,
    }];
    let en_cycle_bytes = serialize_image(
        MAGIC_EN_DICT,
        0,
        &[bytemuck::cast_slice(&en_cycle), &[], &[]],
    );
    assert!(EnDict::from_bytes(&en_cycle_bytes).is_err());

    // EnDict: empty posting string rejected.
    let en_empty_post_node = [EnTrieNode {
        child_bitmap: 0,
        children_off: 0,
        postings_off: 0,
        postings_len: 1,
        _pad: 0,
        _pad2: 0,
    }];
    let en_empty_bytes = serialize_image(
        MAGIC_EN_DICT,
        0,
        &[
            bytemuck::cast_slice(&en_empty_post_node),
            bytemuck::cast_slice(&empty_posting),
            b"abc",
        ],
    );
    assert!(EnDict::from_bytes(&en_empty_bytes).is_err());

    // EnDict::lookup_prefix contract: returns `(word, raw_ln_prob, extra_len)` and respects 0 limits.
    let en_ok = build_test_en_dict(&[("help", -6.0), ("hello", -5.5)]);
    assert!(en_ok.lookup_prefix(b"hel", 0, 5).is_empty());
    assert!(en_ok.lookup_prefix(b"hel", 5, 0).is_empty());
    let pref = en_ok.lookup_prefix(b"hel", 5, 5);
    assert_eq!(pref[0].0, "hello");
    assert!((pref[0].1 - (-5.5)).abs() < 1e-3);
    assert_eq!(pref[0].2, 2);
    assert_eq!(pref[1].0, "help");
    assert!((pref[1].1 - (-6.0)).abs() < 1e-3);
    assert_eq!(pref[1].2, 1);

    // StaticLm: length mismatch, unsorted hashes/keys, and OOB trigram prefix index rejected.
    let lm_mismatch = serialize_image(
        MAGIC_LM,
        0,
        &[
            bytemuck::cast_slice(&[1u64, 2u64]),
            bytemuck::cast_slice(&[LmUnigram {
                log_prob_q: -5000,
                backoff_q: -500,
            }]),
            &[],
            &[],
            &[],
            &[],
        ],
    );
    assert!(StaticLm::from_bytes(&lm_mismatch).is_err());

    let lm_unsorted_u = serialize_image(
        MAGIC_LM,
        0,
        &[
            bytemuck::cast_slice(&[20u64, 10u64]),
            bytemuck::cast_slice(&[
                LmUnigram { log_prob_q: -5000, backoff_q: -500 },
                LmUnigram { log_prob_q: -5000, backoff_q: -500 },
            ]),
            &[],
            &[],
            &[],
            &[],
        ],
    );
    assert!(StaticLm::from_bytes(&lm_unsorted_u).is_err());

    let lm_unsorted_b = serialize_image(
        MAGIC_LM,
        0,
        &[
            bytemuck::cast_slice(&[10u64, 20u64]),
            bytemuck::cast_slice(&[
                LmUnigram { log_prob_q: -5000, backoff_q: -500 },
                LmUnigram { log_prob_q: -5000, backoff_q: -500 },
            ]),
            bytemuck::cast_slice(&[2u64, 1u64]),
            bytemuck::cast_slice(&[
                LmBigram { log_prob_q: -4000, backoff_q: 0 },
                LmBigram { log_prob_q: -4000, backoff_q: 0 },
            ]),
            &[],
            &[],
        ],
    );
    assert!(StaticLm::from_bytes(&lm_unsorted_b).is_err());

    let lm_oob_tri = serialize_image(
        MAGIC_LM,
        0,
        &[
            bytemuck::cast_slice(&[10u64, 20u64]),
            bytemuck::cast_slice(&[
                LmUnigram { log_prob_q: -5000, backoff_q: -500 },
                LmUnigram { log_prob_q: -5000, backoff_q: -500 },
            ]),
            bytemuck::cast_slice(&[1u64]),
            bytemuck::cast_slice(&[LmBigram { log_prob_q: -4000, backoff_q: -200 }]),
            // bg_id = 5 >= b_keys.len() (1) must be rejected.
            bytemuck::cast_slice(&[5u64 << 32]),
            bytemuck::cast_slice(&[-3000i16]),
        ],
    );
    assert!(StaticLm::from_bytes(&lm_oob_tri).is_err());
}

#[test]
fn calibrated_multichar_polyphone_applies_conditional_reading_penalty() {
    // Models `大夫` (`lm_u = -11.16`, `da'fu` cond_ln = -1.32 -> -12.48, `dai'fu` cond_ln = -0.31 -> -11.47)
    // competing against `答复` (`lm_u = -11.67`, `da'fu` cond_ln = 0.0 -> -11.67).
    let zh = build_test_zh_dict_with_flags(
        &[
            ("答复", "da fu", -11.67),
            ("大夫", "da fu", -12.48),
            ("大夫", "dai fu", -11.47),
            ("代付", "dai fu", -14.01),
        ],
        FLAG_LM_CALIBRATED,
    );
    let lm = build_test_lm(
        &[
            ("<unk>", -14.44, 0.0),
            ("答复", -11.67, -0.4),
            ("大夫", -11.16, -0.36),
            ("代付", -14.01, 0.0),
        ],
        &[],
    );
    let engine = Engine::new(
        zh,
        None,
        Some(lm),
        UserMemory::in_memory(MemoryConfig::default()),
        DecoderConfig::default(),
    );

    let dafu = engine.decode_raw("dafu", None);
    let dafu_texts: Vec<&str> = dafu.candidates.iter().take(2).map(|c| c.text.as_str()).collect();
    assert_eq!(dafu_texts, vec!["答复", "大夫"]);

    let daifu = engine.decode_raw("daifu", None);
    assert_eq!(daifu.candidates[0].text, "大夫");
}

#[test]
fn symbol_anchored_known_en_token_does_not_swallow_preceding_pinyin() {
    let zh = build_test_zh_dict(&[
        ("写", "xie", -8.0),
        ("一", "yi", -4.7),
        ("个", "ge", -5.2),
        ("程序", "cheng xu", -9.0),
    ]);
    let en = build_test_en_dict(&[("C++", -9.5)]);
    let engine = Engine::new(
        zh,
        Some(en),
        None,
        UserMemory::in_memory(MemoryConfig::default()),
        DecoderConfig::default(),
    );
    let res = engine.decode_raw("xieyigec++chengxu", None);
    assert_eq!(res.candidates[0].text, "写一个C++程序");
    assert!(
        !res.candidates
            .iter()
            .filter(|c| c.kind != CandidateKind::RawAscii)
            .any(|c| c.text.contains("gec++")),
        "known suffix `c++` must not fabricate bogus OOV `gec++`: {:?}",
        res.candidates.iter().map(|c| &c.text).collect::<Vec<_>>()
    );
}

#[test]
fn mid_sentence_jianpin_single_char_and_trigram_disambiguate_context() {
    // 1. Mid-sentence single-initial jianpin (`haowguanxi` -> `毫 + 无 + 关系`).
    let zh = build_test_zh_dict_with_flags(
        &[
            ("毫", "hao", -9.90),
            ("好", "hao", -6.46),
            ("无", "wu", -7.58),
            ("我", "wo", -5.44),
            ("为", "wei", -5.74),
            ("好玩", "hao wan", -11.28),
            ("毫无", "hao wu", -13.84),
            ("关系", "guan xi", -8.03),
            ("了", "le", -4.75),
            ("这个", "zhe ge", -7.82),
            ("任务", "ren wu", -8.81),
            ("人物", "ren wu", -8.75),
        ],
        FLAG_LM_CALIBRATED,
    );
    let lm = build_test_lm_3(
        &[
            ("<unk>", -14.44, 0.0),
            ("毫", -9.90, -1.47),
            ("好", -6.46, -0.89),
            ("无", -7.58, -0.82),
            ("我", -5.44, -1.21),
            ("为", -5.74, -0.67),
            ("好玩", -11.28, -0.57),
            ("毫无", -13.84, -0.30),
            ("关系", -8.03, -0.85),
            ("了", -4.75, -0.73),
            ("这个", -7.82, -0.73),
            ("任务", -8.81, -0.69),
            ("人物", -8.75, -0.90),
        ],
        &[
            ("毫", "无", -0.94, -0.40),
            ("无", "关系", -7.81, 0.0),
            ("好", "无", -7.79, 0.0),
            ("了", "这个", -7.57, -0.50),
            ("这个", "人物", -6.34, 0.0),
            ("这个", "任务", -7.49, 0.0),
        ],
        &[
            ("毫", "无", "关系", -3.69),
            ("了", "这个", "任务", -6.09),
        ],
    );
    let engine = Engine::new(
        zh,
        None,
        Some(lm),
        UserMemory::in_memory(MemoryConfig::default()),
        DecoderConfig {
            include_trace: true,
            ..Default::default()
        },
    );

    let r1 = engine.decode_raw("haowguanxi", None);
    assert_eq!(r1.candidates[0].text, "毫无关系");
    let trace_sum1: f32 = r1.top_trace.iter().map(|s| s.step_total).sum();
    assert!((trace_sum1 - r1.candidates[0].score).abs() < 1e-3);

    // 2. 3-gram context (`了 这个 任务 = -6.09`) overrides 2-gram competitor
    //    (`bo2(-0.50) + 这个 人物 (-6.34) = -6.84`).
    let r2 = engine.decode_raw("lezhegerenwu", None);
    assert_eq!(r2.candidates[0].text, "了这个任务");
    let trace_sum2: f32 = r2.top_trace.iter().map(|s| s.step_total).sum();
    assert!((trace_sum2 - r2.candidates[0].score).abs() < 1e-3);
}

#[test]
fn backspace_after_commit_undoes_learning_and_aligns_context() {
    let mut engine = make_fixture_engine();
    let mut session = Session::new(7);

    // 1. Accidental commit of OOV English typo ("daachrse"), immediately backspaced:
    //    must undo learning on the first backspace so the typo does not stick.
    for c in "daachrse".chars() {
        session.push_char(c, &engine);
    }
    assert_eq!(session.commit_raw(&mut engine).as_deref(), Some("daachrse"));
    assert!(engine.memory().en_unigram_count("daachrse") > 0.5);

    assert_eq!(
        session.on_committed_backspace(1, &mut engine).as_deref(),
        Some("daachrse")
    );
    assert_eq!(engine.memory().en_unigram_count("daachrse"), 0.0);
    // Subsequent backspaces through the same commit do not double-trigger undo.
    assert_eq!(session.on_committed_backspace(7, &mut engine), None);

    // 2. Accidental Chinese selection ("隐形") immediately deleted: its boost vanishes
    //    and prior context before the mistake is restored.
    for c in "zhongguo".chars() {
        session.push_char(c, &engine);
    }
    assert_eq!(session.select_highlighted(&mut engine).as_deref(), Some("中国"));

    for c in "yinxing".chars() {
        session.push_char(c, &engine);
    }
    assert_eq!(session.select_highlighted(&mut engine).as_deref(), Some("隐形"));
    assert!(engine.memory().bigram_count_for("中国", "隐形") > 0.5);

    // Delete "隐形" (2 chars): rolls back both unigram "隐形" and bigram "中国->隐形",
    // and restores "中国" as context for the next word.
    assert_eq!(
        session.on_committed_backspace(1, &mut engine).as_deref(),
        Some("隐形")
    );
    assert_eq!(session.on_committed_backspace(1, &mut engine), None);
    assert_eq!(engine.memory().bigram_count_for("中国", "隐形"), 0.0);

    for c in "yinhang".chars() {
        session.push_char(c, &engine);
    }
    assert_eq!(session.select_highlighted(&mut engine).as_deref(), Some("银行"));
    assert!(
        engine.memory().bigram_count_for("中国", "银行") > 0.5,
        "restored prior context must feed bigram '中国->银行'"
    );

    // 3. Partial deletion of a multi-segment commit ("用Rust写", 6 chars):
    //    deleting "写" (1 char) rolls back the commit AND keeps "Rust" as context.
    session.reset_context(&mut engine);
    for c in "yongrustxie".chars() {
        session.push_char(c, &engine);
    }
    assert_eq!(session.select_highlighted(&mut engine).as_deref(), Some("用Rust写"));
    assert!(engine.memory().bigram_count_for("Rust", "写") > 0.5);

    assert_eq!(
        session.on_committed_backspace(1, &mut engine).as_deref(),
        Some("用Rust写")
    );
    assert_eq!(engine.memory().bigram_count_for("Rust", "写"), 0.0);

    for c in "shurufa".chars() {
        session.push_char(c, &engine);
    }
    assert_eq!(
        session.select_highlighted(&mut engine).as_deref(),
        Some("输入法"),
        "aligned 'Rust' context commits '输入法' cleanly without inserting spaces"
    );
    assert!(
        engine.memory().bigram_count_for("Rust", "输入法") > 0.5,
        "partial delete aligned to segment boundary must preserve 'Rust' context"
    );

    // 4. Context reset (e.g. punctuation/newline) confirms the commit so a later Backspace
    //    deleting the punctuation does NOT undo the earlier word.
    session.reset_context(&mut engine);
    assert_eq!(session.on_committed_backspace(1, &mut engine), None);
    assert!(engine.memory().bigram_count_for("Rust", "输入法") > 0.5);
}

#[test]
fn frequent_function_char_memory_does_not_hijack_multichar_words() {
    // Models typing `的` many times in normal sentences, then typing `jide` (`记得` vs `级+的`)
    // and `yaode` (`要得` picked once vs `要+的`).
    let zh = build_test_zh_dict_with_flags(
        &[
            ("的", "de", -3.11),
            ("级", "ji", -8.17),
            ("记得", "ji de", -9.50),
            ("要", "yao", -5.99),
            ("要得", "yao de", -14.13),
        ],
        FLAG_LM_CALIBRATED,
    );
    let lm = build_test_lm(
        &[
            ("<unk>", -14.44, 0.0),
            ("的", -3.11, -1.45),
            ("级", -8.17, -0.50),
            ("记得", -9.50, -0.40),
            ("要", -5.99, -1.24),
            ("要得", -14.13, 0.0),
        ],
        &[("级", "的", -3.88), ("要", "的", -5.52)],
    );
    let mut engine = Engine::new(
        zh,
        None,
        Some(lm),
        UserMemory::in_memory(MemoryConfig::default()),
        DecoderConfig::default(),
    );

    // Commit `的` 10 times across separate sentences.
    let de_syls = parse_pinyin_sequence("de").unwrap();
    for _ in 0..10 {
        engine.learn_commit(
            None,
            &[LearnedSegment {
                word: "的".into(),
                lang: Lang::Zh,
                syllables: de_syls.clone(),
            }],
            false,
        );
    }

    // `记得` must remain Rank 1 (never hijacked by `级+的`).
    let jide = engine.decode_raw("jide", None);
    assert_eq!(jide.candidates[0].text, "记得");

    // Meanwhile choosing low-prior dialect word `要得` once must still promote it to Rank 1.
    let yaode_syls = parse_pinyin_sequence("yao de").unwrap();
    engine.learn_commit(
        None,
        &[LearnedSegment {
            word: "要得".into(),
            lang: Lang::Zh,
            syllables: yaode_syls,
        }],
        false,
    );
    let yaode = engine.decode_raw("yaode", None);
    assert_eq!(yaode.candidates[0].text, "要得");
}

#[test]
fn low_prob_long_sentence_truncates_secondary_and_ranks_valid_prefixes() {
    // Low-probability 4-word sentence `zhijiedazitiyanshurufa`:
    // - #1 stays the best full conversion ("直接打字体验输入法"),
    // - low-prob #2 full sentence ("直接大字体验输入法") is NOT emitted,
    // - clean prefix "直接" surfaces right at #2 (ahead of dead-end "之际" leaving "e..."
    //   and never emitting mid-syllable jianpin slices like "直接档" splitting `da`).
    let zh = build_test_zh_dict_with_flags(
        &[
            ("直接", "zhi jie", -8.29),
            ("之际", "zhi ji", -10.75),
            ("直接档", "zhi jie dang", -14.0),
            ("鹅", "e", -9.5),
            ("打字", "da zi", -13.61),
            ("大字", "da zi", -14.27),
            ("体验", "ti yan", -9.43),
            ("输入法", "shu ru fa", -12.54),
            ("直", "zhi", -7.5),
            ("接", "jie", -7.8),
        ],
        FLAG_LM_CALIBRATED,
    );
    let lm = build_test_lm(
        &[
            ("<unk>", -14.44, 0.0),
            ("直接", -8.29, 0.0),
            ("之际", -10.75, 0.0),
            ("直接档", -14.0, 0.0),
            ("鹅", -9.5, 0.0),
            ("打字", -13.61, 0.0),
            ("大字", -14.27, 0.0),
            ("体验", -9.43, 0.0),
            ("输入法", -12.54, 0.0),
            ("直", -7.5, 0.0),
            ("接", -7.8, 0.0),
        ],
        &[],
    );
    let engine = Engine::new(
        zh,
        None,
        Some(lm),
        UserMemory::in_memory(MemoryConfig::default()),
        DecoderConfig::default(),
    );

    let res = engine.decode_raw("zhijiedazitiyanshurufa", None);
    assert_eq!(res.candidates[0].text, "直接打字体验输入法");
    assert_eq!(
        res.candidates[1].text, "直接",
        "rank 2 must truncate to clean prefix instead of a low-prob full sentence: {:?}",
        res.candidates.iter().take(5).map(|c| &c.text).collect::<Vec<_>>()
    );
    assert!(
        !res.candidates.iter().any(|c| c.text == "直接大字体验输入法"),
        "low-prob secondary full sentence must be truncated"
    );
    assert!(
        !res.candidates.iter().any(|c| c.text == "直接档"),
        "mid-syllable jianpin slicing `da` must not appear"
    );
    let idx_zhijie = res.candidates.iter().position(|c| c.text == "直接").unwrap();
    if let Some(idx_zhiji) = res.candidates.iter().position(|c| c.text == "之际") {
        assert!(
            idx_zhijie < idx_zhiji,
            "valid continuation prefix '直接' must outrank dead-end split '之际'"
        );
    }
}

#[test]
fn multi_session_isolation_commit_id_guard_and_focus_lost_confirm() {
    let dir = std::env::temp_dir().join(format!("mei_multi_sess_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let wal = dir.join("user.wal");

    let zh = build_test_zh_dict(&[
        ("中国", "zhong guo", -5.0),
        ("银行", "yin hang", -6.0),
        ("写", "xie", -6.0),
        ("一个", "yi ge", -5.2),
    ]);
    let mut engine = Engine::new(
        zh,
        None,
        None,
        UserMemory::open(&wal, MemoryConfig::default()).unwrap(),
        DecoderConfig::default(),
    );
    let mut sess_a = Session::new(7);
    let mut sess_b = Session::new(7);

    // Session A commits "中国", then Session B commits "写一个":
    // Session B must NOT inherit Session A's "中国" context.
    for c in "zhongguo".chars() {
        sess_a.push_char(c, &engine);
    }
    assert_eq!(sess_a.select_highlighted(&mut engine).as_deref(), Some("中国"));

    for c in "xieyige".chars() {
        sess_b.push_char(c, &engine);
    }
    assert_eq!(sess_b.select_highlighted(&mut engine).as_deref(), Some("写一个"));
    assert_eq!(
        engine.memory().bigram_count_for("中国", "写"),
        0.0,
        "sessions must never leak cross-sentence context into each other"
    );

    // Session A backspacing must NOT undo Session B's newer pending commit (`commit_id` guard).
    assert_eq!(sess_a.on_committed_backspace(1, &mut engine), None);
    let xie_syls = parse_pinyin_sequence("xie").unwrap();
    assert!(engine.memory().zh_unigram_count(&xie_syls, "写") > 0.5);

    // Session B backspacing DOES undo its own exact pending commit.
    assert_eq!(
        sess_b.on_committed_backspace(1, &mut engine).as_deref(),
        Some("写一个")
    );
    assert_eq!(engine.memory().zh_unigram_count(&xie_syls, "写"), 0.0);

    // Session A commits "银行", starts composing "zhong", then loses focus:
    // composition clears and the rollback window closes (commit is confirmed for persistence).
    for c in "yinhang".chars() {
        sess_a.push_char(c, &engine);
    }
    assert_eq!(sess_a.select_highlighted(&mut engine).as_deref(), Some("银行"));
    for c in "zhong".chars() {
        sess_a.push_char(c, &engine);
    }
    assert!(sess_a.is_composing());

    sess_a.on_focus_lost(&mut engine);
    assert!(!sess_a.is_composing());
    assert_eq!(sess_a.on_committed_backspace(1, &mut engine), None);

    let yinhang_syls = parse_pinyin_sequence("yin hang").unwrap();
    engine.flush_memory().unwrap();
    let reopened = UserMemory::open(&wal, MemoryConfig::default()).unwrap();
    assert!(
        reopened.zh_unigram_count(&yinhang_syls, "银行") > 0.5,
        "commit confirmed by focus loss must be persisted by the owner's flush"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cross_commit_zh_en_and_utf16_backspace_restores_context() {
    let mut engine = make_fixture_engine();
    let mut session = Session::new(7);

    // 1. Cross-commit ZH -> EN commits verbatim without inserting a leading space,
    //    and deleting "Rust" (4 chars) restores prior "用" context cleanly.
    for c in "yong".chars() {
        session.push_char(c, &engine);
    }
    assert_eq!(session.select_highlighted(&mut engine).as_deref(), Some("用"));

    for c in "rust".chars() {
        session.push_char(c, &engine);
    }
    assert_eq!(session.select_highlighted(&mut engine).as_deref(), Some("Rust"));
    assert!(engine.memory().bigram_count_for("用", "Rust") > 0.5);

    assert_eq!(
        session.on_committed_backspace(1, &mut engine).as_deref(),
        Some("Rust")
    );
    assert_eq!(engine.memory().bigram_count_for("用", "Rust"), 0.0);
    // Delete remaining "Rus" (3 chars) -> exact boundary restores "用" context.
    assert_eq!(session.on_committed_backspace(3, &mut engine), None);

    for c in "shurufa".chars() {
        session.push_char(c, &engine);
    }
    assert_eq!(session.select_highlighted(&mut engine).as_deref(), Some("输入法"));
    assert!(
        engine.memory().bigram_count_for("用", "输入法") > 0.5,
        "deleting full EN commit must restore prior '用' context"
    );

    // 2. UTF-16 backspace aligns accurately across non-BMP surrogate pairs (2 UTF-16 code units).
    let zh_extb = build_test_zh_dict(&[
        ("用", "yong", -5.0),
        ("𠀀", "he", -5.0),
        ("写", "xie", -5.0),
    ]);
    let mut eng_u16 = Engine::new(
        zh_extb,
        None,
        None,
        UserMemory::in_memory(MemoryConfig::default()),
        DecoderConfig::default(),
    );
    let mut s_u16 = Session::new(7);
    assert_eq!(utf16_len("𠀀"), 2);

    for c in "yong".chars() {
        s_u16.push_char(c, &eng_u16);
    }
    assert_eq!(s_u16.select_highlighted(&mut eng_u16).as_deref(), Some("用"));

    for c in "he".chars() {
        s_u16.push_char(c, &eng_u16);
    }
    assert_eq!(s_u16.select_highlighted(&mut eng_u16).as_deref(), Some("𠀀"));
    assert!(eng_u16.memory().bigram_count_for("用", "𠀀") > 0.5);

    // Deleting 2 UTF-16 code units deletes the entire surrogate pair and restores "用".
    assert_eq!(
        s_u16.on_committed_backspace_utf16(2, &mut eng_u16).as_deref(),
        Some("𠀀")
    );
    assert_eq!(eng_u16.memory().bigram_count_for("用", "𠀀"), 0.0);

    for c in "xie".chars() {
        s_u16.push_char(c, &eng_u16);
    }
    assert_eq!(s_u16.select_highlighted(&mut eng_u16).as_deref(), Some("写"));
    assert!(
        eng_u16.memory().bigram_count_for("用", "写") > 0.5,
        "UTF-16 backspace across surrogate pair must restore prior context"
    );
}

#[test]
fn partial_lock_commit_raw_preserves_locked_zh_and_guards_apostrophe_pinyin() {
    let mut engine = make_fixture_engine();
    let mut session = Session::new(7);

    // 1. Lock "用" in "yongdaachorse", then Enter (`commit_raw`):
    //    must preserve "用", learn ONLY "daachorse" (and bigram "用->daachorse"), not "yongdaachorse".
    for c in "yongdaachorse".chars() {
        session.push_char(c, &engine);
    }
    let idx_yong = session.candidates().iter().position(|c| c.text == "用").unwrap();
    assert!(session.select_global(idx_yong, &mut engine).is_none());
    assert_eq!(session.remaining_input(), "daachorse");

    assert_eq!(session.commit_raw(&mut engine).as_deref(), Some("用daachorse"));
    assert!(engine.memory().en_unigram_count("daachorse") > 0.5);
    assert_eq!(engine.memory().en_unigram_count("yongdaachorse"), 0.0);
    assert!(engine.memory().bigram_count_for("用", "daachorse") > 0.5);

    // 2. Lock "用" with pure-pinyin tail "shurufa": keeps "用", learns NO English word.
    session.reset_context(&mut engine);
    for c in "yongshurufa".chars() {
        session.push_char(c, &engine);
    }
    let idx_yong2 = session.candidates().iter().position(|c| c.text == "用").unwrap();
    assert!(session.select_global(idx_yong2, &mut engine).is_none());
    assert_eq!(session.commit_raw(&mut engine).as_deref(), Some("用shurufa"));
    assert_eq!(engine.memory().en_unigram_count("shurufa"), 0.0);
    assert_eq!(engine.memory().en_unigram_count("yongshurufa"), 0.0);

    // 3. Lock "用" with `commit_raw_without_learning`: keeps "用", learns nothing.
    for c in "yongtokio".chars() {
        session.push_char(c, &engine);
    }
    let idx_yong3 = session.candidates().iter().position(|c| c.text == "用").unwrap();
    assert!(session.select_global(idx_yong3, &mut engine).is_none());
    assert_eq!(
        session.commit_raw_without_learning(&mut engine).as_deref(),
        Some("用tokio")
    );
    assert_eq!(engine.memory().en_unigram_count("tokio"), 0.0);

    // 4. Apostrophe-separated valid pinyin `xi'an` must NOT be learned into English memory.
    for c in "xi'an".chars() {
        session.push_char(c, &engine);
    }
    assert_eq!(session.commit_raw(&mut engine).as_deref(), Some("xi'an"));
    assert_eq!(engine.memory().en_unigram_count("xi'an"), 0.0);
}

#[test]
fn forget_highlighted_clears_matching_last_committed_context() {
    let mut engine = make_fixture_engine();
    let mut session = Session::new(7);

    // Commit "隐形", then immediately compose "yinxing" and forget "隐形".
    for c in "yinxing".chars() {
        session.push_char(c, &engine);
    }
    assert_eq!(session.select_highlighted(&mut engine).as_deref(), Some("隐形"));

    for c in "yinxing".chars() {
        session.push_char(c, &engine);
    }
    assert_eq!(session.forget_highlighted(&mut engine).as_deref(), Some("隐形"));
    session.clear();

    // Next commit "银行" must NOT record a dangling bigram from tombstoned "隐形".
    for c in "yinhang".chars() {
        session.push_char(c, &engine);
    }
    assert_eq!(session.select_highlighted(&mut engine).as_deref(), Some("银行"));
    assert_eq!(
        engine.memory().bigram_count_for("隐形", "银行"),
        0.0,
        "forgetting the last committed word must clear last_committed to prevent dangling bigrams"
    );
}

#[test]
fn preedit_mid_edit_cursor_and_utf16_view_spans() {
    let mut engine = make_fixture_engine();
    let mut session = Session::new(7);

    // Mid-edit insertion & deletion inside preedit fixes "zhoguo" -> "zhongguo" ("中国").
    for c in "zhoguo".chars() {
        session.push_char(c, &engine);
    }
    session.move_cursor(-3); // "zho|guo"
    assert_eq!(session.cursor(), 3);
    session.push_char('n', &engine);
    session.push_char('g', &engine);
    assert_eq!(session.raw_input(), "zhongguo");
    assert_eq!(session.candidates()[0].text, "中国");

    // Insert & backspace mid-edit, then Home + forward delete.
    session.push_char('x', &engine); // "zhongx|guo"
    session.backspace(&engine); // deletes 'x' before cursor
    assert_eq!(session.raw_input(), "zhongguo");
    session.move_cursor_home();
    session.push_char('z', &engine);
    session.move_cursor_home();
    session.delete_forward(&engine);
    session.move_cursor_end();
    assert_eq!(session.raw_input(), "zhongguo");

    // Multi-segment remaining spans with no locked prefix.
    session.clear();
    for c in "yongrustxie".chars() {
        session.push_char(c, &engine);
    }
    let view_multi = session.preedit_view();
    assert_eq!(view_multi.text, "yongrustxie");
    assert_eq!(view_multi.locked_bytes, 0);
    assert_eq!(view_multi.locked_utf16, 0);
    assert_eq!(view_multi.cursor_bytes, 11);
    assert_eq!(view_multi.cursor_utf16, 11);
    assert_eq!(view_multi.total_utf16, 11);
    assert_eq!(view_multi.remaining_segment_spans_utf16, vec![(0, 4), (4, 8), (8, 11)]);

    // Partial lock "中国" + mid-edit cursor in "ren|min": verify exact byte & UTF-16 offsets.
    session.clear();
    for c in "zhongguorenmin".chars() {
        session.push_char(c, &engine);
    }
    let idx_zg = session.candidates().iter().position(|c| c.text == "中国").unwrap();
    assert!(session.select_global(idx_zg, &mut engine).is_none());
    session.move_cursor(-3); // "ren|min"

    let view = session.preedit_view();
    assert_eq!(view.text, "中国 renmin");
    assert_eq!(view.locked_bytes, 6);
    assert_eq!(view.locked_utf16, 2);
    assert_eq!(view.cursor_bytes, 10); // "中国 ren" = 6 + 1 + 3
    assert_eq!(view.cursor_utf16, 6); // 2 + 1 + 3
    assert_eq!(view.total_utf16, 9); // 2 + 1 + 6
    assert_eq!(view.remaining_segment_spans_utf16, vec![(3, 9)]);
}

#[test]
fn session_input_mode_paired_quotes_and_digit_punctuation_guard() {
    let mut engine = make_fixture_engine();
    let mut session = Session::new(7);

    assert_eq!(session.input_mode(), InputMode::Zh);
    assert!(session.full_width_punct());

    // Paired quotes alternate cleanly even across context resets.
    assert_eq!(session.map_punctuation('"'), Some("“"));
    session.reset_context(&mut engine);
    assert_eq!(session.map_punctuation('"'), Some("”"));
    assert_eq!(session.map_punctuation('\''), Some("‘"));
    assert_eq!(session.map_punctuation('\''), Some("’"));

    // Digit guard keeps '.' and ':' half-width immediately after digits (`3.14`, `12:30`),
    // while a second '.' reverts to full-width '。'.
    session.note_direct_text('3', &mut engine);
    assert_eq!(session.map_punctuation('.'), None);
    assert_eq!(session.map_punctuation('.'), Some("。"));
    session.note_direct_text('2', &mut engine);
    assert_eq!(session.map_punctuation(':'), None);
    assert_eq!(session.map_punctuation(':'), Some("："));

    // Full mapping table check.
    for (ch, expected) in [
        (',', "，"),
        ('?', "？"),
        ('!', "！"),
        (';', "；"),
        ('(', "（"),
        (')', "）"),
        ('[', "【"),
        (']', "】"),
        ('<', "《"),
        ('>', "》"),
        ('\\', "、"),
        ('^', "……"),
        ('_', "——"),
        ('~', "～"),
        ('$', "￥"),
    ] {
        assert_eq!(session.map_punctuation(ch), Some(expected));
    }

    // Half-width punctuation toggle and En mode both pass punctuation verbatim.
    session.set_full_width_punct(false);
    assert_eq!(session.map_punctuation('.'), None);
    assert_eq!(session.map_punctuation('"'), None);

    session.set_full_width_punct(true);
    assert_eq!(session.toggle_input_mode(&mut engine), InputMode::En);
    assert_eq!(session.map_punctuation(','), None);
    assert_eq!(session.map_punctuation('.'), None);
}

#[test]
fn wal_out_of_order_replay_and_snapshot_reload_compaction_budget() {
    let dir = std::env::temp_dir().join(format!("mei_wal_norm_snap_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Out-of-order WAL replay keeps Dirichlet posterior strictly normalized (sum == 1.0).
    let ooo_wal = dir.join("ooo.wal");
    std::fs::write(
        &ooo_wal,
        "U\t100\tZ\ta\t甲\t1.0\nU\t10\tZ\ta\t乙\t1.0\nB\t100\t前\t甲\t1.0\nB\t10\t前\t乙\t1.0\n",
    )
    .unwrap();
    let cfg_ooo = MemoryConfig {
        half_life_ticks: 50.0,
        unigram_prior: 100.0,
        bigram_prior: 10.0,
        ..Default::default()
    };
    let mem_ooo = UserMemory::open(&ooo_wal, cfg_ooo).unwrap();
    let s_a = parse_pinyin_sequence("a").unwrap();
    let sum_prob: f32 = [("甲", 0.5f32), ("乙", 0.3f32), ("丙", 0.2f32)]
        .iter()
        .map(|&(w, p0)| {
            let ln_p0 = p0.ln();
            let cw = mem_ooo.zh_unigram_count(&s_a, w);
            let (du, db) = mem_ooo.adapt_transition_ln(ln_p0, ln_p0, cw, "前", w);
            (ln_p0 + du + db).exp()
        })
        .sum();
    assert!(
        (sum_prob - 1.0).abs() < 1e-4,
        "out-of-order WAL replay must preserve normalized posterior sum == 1.0, got {sum_prob}"
    );

    // 2. Snapshot with 10 baseline entries reloaded under `compact_after_ops = 5`:
    //    first incremental commit appends instead of immediately rewriting the whole snapshot;
    //    auto-compaction fires only after 5 incremental ops.
    let snap_wal = dir.join("snap.wal");
    let s_ce = parse_pinyin_sequence("ce shi").unwrap();
    {
        let mut mem = UserMemory::open(&snap_wal, MemoryConfig::default()).unwrap();
        for i in 0..10 {
            mem.learn_commit(
                None,
                &[LearnedSegment {
                    word: format!("基线{i}"),
                    lang: Lang::Zh,
                    syllables: s_ce.clone(),
                }],
                false,
            );
        }
        mem.compact().unwrap();
    }
    let before_snap_header = std::fs::read_to_string(&snap_wal)
        .unwrap()
        .lines()
        .next()
        .unwrap()
        .to_string();
    assert_eq!(before_snap_header, "S\t10");

    let mut reopened = UserMemory::open(
        &snap_wal,
        MemoryConfig {
            compact_after_ops: 5,
            ..Default::default()
        },
    )
    .unwrap();
    reopened.learn_commit(
        None,
        &[LearnedSegment {
            word: "新增1".into(),
            lang: Lang::Zh,
            syllables: s_ce.clone(),
        }],
        false,
    );
    reopened.flush().unwrap();
    let after_one = std::fs::read_to_string(&snap_wal).unwrap();
    assert_eq!(
        after_one.lines().next().unwrap(),
        "S\t10",
        "first commit after snapshot reload must append incrementally, not immediately re-compact"
    );
    assert!(after_one.contains("新增1"));

    for i in 2..=5 {
        reopened.learn_commit(
            None,
            &[LearnedSegment {
                word: format!("新增{i}"),
                lang: Lang::Zh,
                syllables: s_ce.clone(),
            }],
            false,
        );
    }
    reopened.flush().unwrap();
    let after_five = std::fs::read_to_string(&snap_wal).unwrap();
    assert_eq!(
        after_five.lines().next().unwrap(),
        "S\t15",
        "reaching compact_after_ops incremental ops must auto-compact snapshot"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn half_typed_pinyin_enter_does_not_pollute_en_memory_and_shurf_matches_shurufa() {
    let zh = build_test_zh_dict(&[
        ("输入法", "shu ru fa", -8.0),
        ("输入", "shu ru", -7.5),
        ("书", "shu", -6.0),
        ("乳房", "ru fang", -10.5),
        ("中国", "zhong guo", -6.5),
    ]);
    let mut engine = Engine::new(
        zh,
        None,
        None,
        UserMemory::in_memory(MemoryConfig::default()),
        DecoderConfig::default(),
    );

    // 1. Mid-word jianpin `shurf` (`shu + r + f`) and trailing prefix `shuruf`
    //    must both rank `输入法` #1 instead of splitting into `书` + `乳房`.
    assert_eq!(engine.decode_raw("shuruf", None).candidates[0].text, "输入法");
    assert_eq!(engine.decode_raw("shurf", None).candidates[0].text, "输入法");

    // 2. Pressing Enter on half-typed pinyin (`shuruf`, `shurf`, `ruf`, `shad`, `zhongg`)
    //    commits raw text verbatim without polluting English UserMemory.
    let mut session = Session::new(7);
    for raw in ["shuruf", "shurf", "ruf", "shad", "zhongg"] {
        for c in raw.chars() {
            session.push_char(c, &engine);
        }
        assert_eq!(session.commit_raw(&mut engine).as_deref(), Some(raw));
        assert_eq!(
            engine.memory().en_unigram_count(raw),
            0.0,
            "half-typed pinyin `{raw}` must not be learned into English UserMemory"
        );
    }

    // 3. Genuine English OOVs (non-pinyin tokens) are still learned on Enter and can be forgotten.
    for raw in ["daachorse", "tokio", "don't", "Rust"] {
        for c in raw.chars() {
            session.push_char(c, &engine);
        }
        assert_eq!(session.commit_raw(&mut engine).as_deref(), Some(raw));
        assert!(
            engine.memory().en_unigram_count(raw) > 0.0,
            "English OOV `{raw}` should be learned on Enter"
        );
    }

    // 4. `forget_in_page` forgets a specific candidate by page index.
    for c in "tokio".chars() {
        session.push_char(c, &engine);
    }
    let idx = session
        .current_page_candidates()
        .iter()
        .position(|c| c.text == "tokio")
        .expect("learned tokio should appear");
    assert_eq!(session.forget_in_page(idx, &mut engine).as_deref(), Some("tokio"));
    assert_eq!(engine.memory().en_unigram_count("tokio"), 0.0);
    assert!(engine.memory().is_tombstoned("tokio"));
}

#[test]
fn user_memory_boost_on_top1_never_evicts_close_short_secondary_sentence() {
    let zh = build_test_zh_dict(&[
        ("可以", "ke yi", -6.4),
        ("对", "dui", -6.0),
        ("的", "de", -6.05),
        ("孔颖达", "kong ying da", -14.5),
    ]);
    let lm = build_test_lm(
        &[
            ("<unk>", -14.4, 0.0),
            ("可以", -6.4, -0.3),
            ("对", -6.0, -0.3),
            ("的", -6.05, -0.3),
            ("孔颖达", -14.5, -0.3),
        ],
        &[("可以", "对", -5.98), ("可以", "的", -6.01)],
    );
    let mut engine = Engine::new(
        zh,
        None,
        Some(lm),
        UserMemory::in_memory(MemoryConfig::default()),
        DecoderConfig::default(),
    );

    // Commit "可以对" 3 times so UserMemory gives it a strong >3.5 nat boost over "可以的".
    let mut session = Session::new(7);
    for _ in 0..3 {
        for c in "kyd".chars() {
            session.push_char(c, &engine);
        }
        assert_eq!(session.select_highlighted(&mut engine).as_deref(), Some("可以对"));
        session.reset_context(&mut engine);
    }

    // Even with "可以对" heavily boosted in UserMemory, close static alternative "可以的"
    // must still be surfaced right after it (never pruned by the static 2.2 gap check).
    let texts: Vec<String> = engine
        .decode_raw("kyd", None)
        .candidates
        .into_iter()
        .map(|c| c.text)
        .collect();
    assert!(
        texts.iter().take(3).any(|t| t == "可以的"),
        "expected 可以的 near top of kyd candidates after 可以对 boost, got {texts:?}"
    );
}

#[test]
fn symbols_attach_greek_and_emoji_without_polluting_viterbi_or_user_memory() {
    use mei_core::format::{hash_word, serialize_image, SymEntry, SymVal, MAGIC_SYMBOLS};
    use mei_core::symbols::SymbolTable;

    fn build_test_symbols(pairs: &[(&str, &[&str])]) -> SymbolTable {
        let mut hashed: Vec<(u64, &str, &[&str])> =
            pairs.iter().map(|&(k, vs)| (hash_word(k), k, vs)).collect();
        hashed.sort_by_key(|x| x.0);
        let mut entries = Vec::new();
        let mut vals = Vec::new();
        let mut strings = Vec::new();
        for (h, k, vs) in hashed {
            let key_off = strings.len() as u32;
            strings.extend_from_slice(k.as_bytes());
            let val_off = vals.len() as u32;
            for &v in vs {
                let str_off = strings.len() as u32;
                strings.extend_from_slice(v.as_bytes());
                vals.push(SymVal {
                    str_off,
                    str_len: v.len() as u16,
                    _pad: 0,
                });
            }
            entries.push(SymEntry {
                key_hash: h,
                key_off,
                val_off,
                key_len: k.len() as u16,
                val_count: vs.len() as u16,
                _pad: 0,
            });
        }
        let bytes = serialize_image(
            MAGIC_SYMBOLS,
            0,
            &[
                bytemuck::cast_slice(&entries),
                bytemuck::cast_slice(&vals),
                &strings,
            ],
        );
        SymbolTable::from_bytes(&bytes).unwrap()
    }

    let zh = build_test_zh_dict(&[
        ("开心", "kai xin", -6.5),
        ("皮肤", "pi fu", -6.8),
        ("批", "pi", -6.0),
        ("这是", "zhe shi", -6.0),
    ]);
    let en = build_test_en_dict(&[("alpha", -7.0)]);
    let mut engine = Engine::new(
        zh,
        Some(en),
        None,
        UserMemory::in_memory(MemoryConfig::default()),
        DecoderConfig::default(),
    );
    engine.set_symbols(Some(build_test_symbols(&[
        ("alpha", &["α", "Α"]),
        ("Alpha", &["Α", "α"]),
        ("pi", &["π", "Π"]),
        ("开心", &["😄", "😃"]),
    ])));

    // 1. `alpha` surfaces `α` and `Α` right after `alpha` without displacing #1.
    let alpha_res = engine.decode_raw("alpha", None);
    let alpha_top: Vec<&str> = alpha_res.candidates.iter().take(3).map(|c| c.text.as_str()).collect();
    assert_eq!(alpha_top, vec!["alpha", "α", "Α"]);

    // 2. `Alpha` surfaces uppercase `Α` before lowercase `α`.
    let cap_alpha = engine.decode_raw("Alpha", None);
    let cap_top: Vec<&str> = cap_alpha.candidates.iter().take(3).map(|c| c.text.as_str()).collect();
    assert_eq!(&cap_top[1..3], &["Α", "α"]);

    // 3. `kaixin` attaches emoji right after `开心` without displacing `开心`.
    let kx = engine.decode_raw("kaixin", None);
    let kx_top: Vec<&str> = kx.candidates.iter().take(3).map(|c| c.text.as_str()).collect();
    assert_eq!(kx_top, vec!["开心", "😄", "😃"]);

    // 4. Multi-syllable Chinese `pifu` ("皮肤") is NOT polluted by `pi -> π`.
    let pifu = engine.decode_raw("pifu", None);
    assert_eq!(pifu.candidates[0].text, "皮肤");
    assert!(!pifu.candidates.iter().any(|c| c.text == "π"));

    // 5. Selecting a symbol or emoji commits verbatim without writing dirty UserMemory entries.
    let mut session = Session::new(7);
    for c in "alpha".chars() {
        session.push_char(c, &engine);
    }
    let idx_sym = session
        .candidates()
        .iter()
        .position(|c| c.text == "α")
        .expect("α must be present");
    assert_eq!(session.select_global(idx_sym, &mut engine).as_deref(), Some("α"));
    assert_eq!(engine.memory().en_unigram_count("α"), 0.0);
    assert_eq!(engine.memory().en_unigram_count("alpha"), 0.0);
}

#[test]
fn accidental_rare_char_and_bigram_never_hijack_common_homophones_or_words() {
    // Models real `mei` / `meimei` / `meizhege` scenario:
    // - `每` (-6.81) and `没` (-7.48) are common; `枚` (-10.18) is rare but has static
    //   bigram `每 -> 枚` (-7.53).
    // - After choosing `没`/`每` several times and accidentally committing `枚` once
    //   (plus `每 -> 枚` and `枚 -> 枚` and `枚 -> 这个`), `每`/`没` must stay Top-2 on
    //   standalone `mei` and after `没`, `枚` must not hijack Rank-1 after `枚`,
    //   `妹妹` must beat `没没`, and `没这个` must beat `枚这个`.
    let zh = build_test_zh_dict_with_flags(
        &[
            ("每", "mei", -6.81),
            ("没", "mei", -7.48),
            ("美", "mei", -8.47),
            ("枚", "mei", -10.18),
            ("妹妹", "mei mei", -10.45),
            ("这个", "zhe ge", -7.82),
        ],
        FLAG_LM_CALIBRATED,
    );
    let lm = build_test_lm(
        &[
            ("<unk>", -14.44, 0.0),
            ("每", -6.81, -1.72),
            ("没", -7.48, -0.37),
            ("美", -8.47, -0.50),
            ("枚", -10.18, -0.25),
            ("妹妹", -10.45, -0.30),
            ("这个", -7.82, -0.50),
        ],
        &[
            ("每", "每", -7.13),
            ("每", "枚", -7.53),
            ("枚", "枚", -8.20),
            ("没", "这个", -6.43),
            ("枚", "这个", -8.08),
        ],
    );
    let mut engine = Engine::new(
        zh,
        None,
        Some(lm),
        UserMemory::in_memory(MemoryConfig::default()),
        DecoderConfig::default(),
    );
    let s_mei = parse_pinyin_sequence("mei").unwrap();
    let s_zhege = parse_pinyin_sequence("zhe ge").unwrap();
    let seg_mei = |w: &str| LearnedSegment {
        word: w.into(),
        lang: Lang::Zh,
        syllables: s_mei.clone(),
    };

    // Simulate repeated `没`/`每`, one accidental `每 -> 枚 -> 枚`, and `枚 -> 这个`.
    let seq: &[(Option<&str>, &str)] = &[
        (None, "没"),
        (Some("没"), "没"),
        (Some("没"), "没"),
        (Some("没"), "每"),
        (Some("每"), "枚"),
        (Some("枚"), "枚"),
        (Some("枚"), "没"),
        (Some("没"), "每"),
        (Some("每"), "没"),
        (Some("没"), "没"),
        (Some("没"), "每"),
        (Some("每"), "没"),
    ];
    for &(prev, cur) in seq {
        engine.learn_commit(prev, &[seg_mei(cur)], false);
    }
    engine.learn_commit(
        Some("枚"),
        &[LearnedSegment {
            word: "这个".into(),
            lang: Lang::Zh,
            syllables: s_zhege,
        }],
        false,
    );

    // 1. Standalone `mei`: `每` & `没` are strictly Top-2, well ahead of `枚`.
    let standalone: Vec<String> = engine
        .decode_raw("mei", None)
        .candidates
        .into_iter()
        .take(2)
        .map(|c| c.text)
        .collect();
    assert!(
        standalone.contains(&"每".to_string()) && standalone.contains(&"没".to_string()),
        "standalone mei Top-2 must be 每 and 没, got {standalone:?}"
    );

    // 2. After `没`: `没` and `每` are strictly Top-2.
    let after_mei_no: Vec<String> = engine
        .decode_raw("mei", Some(("没", Lang::Zh)))
        .candidates
        .into_iter()
        .take(2)
        .map(|c| c.text)
        .collect();
    assert!(
        after_mei_no.contains(&"每".to_string()) && after_mei_no.contains(&"没".to_string()),
        "mei after 没 Top-2 must be 没 and 每, got {after_mei_no:?}"
    );

    // 3. After `枚`: accidental `枚 -> 枚` must NOT hijack Rank-1 over `没`.
    assert_eq!(
        engine.decode_raw("mei", Some(("枚", Lang::Zh))).candidates[0].text,
        "没"
    );

    // 4. `meimei` keeps everyday word `妹妹` at Rank-1 (not hijacked by `没没`).
    assert_eq!(engine.decode_raw("meimei", None).candidates[0].text, "妹妹");

    // 5. `meizhege` keeps `没这个` at Rank-1 (not hijacked by `枚这个`).
    assert_eq!(engine.decode_raw("meizhege", None).candidates[0].text, "没这个");
}

#[test]
fn cross_commit_and_partial_commit_preserve_trigram_context() {
    // 2-gram alone prefers `这个 -> 人物` over `这个 -> 任务`, while 3-gram
    // `完成 + 这个 -> 任务` strongly disambiguates to `任务`.
    let zh = build_test_zh_dict_with_flags(
        &[
            ("完成", "wan cheng", -7.50),
            ("这个", "zhe ge", -6.50),
            ("任务", "ren wu", -8.81),
            ("人物", "ren wu", -8.40),
        ],
        FLAG_LM_CALIBRATED,
    );
    let lm = build_test_lm_3(
        &[
            ("<unk>", -14.0, 0.0),
            ("完成", -7.50, -0.30),
            ("这个", -6.50, -0.30),
            ("任务", -8.81, 0.0),
            ("人物", -8.40, 0.0),
        ],
        &[
            ("完成", "这个", -4.00, -0.50),
            ("这个", "人物", -5.20, 0.0),
            ("这个", "任务", -5.90, 0.0),
        ],
        &[("完成", "这个", "任务", -2.20)],
    );
    let mut engine = Engine::new(
        zh,
        None,
        Some(lm),
        UserMemory::in_memory(MemoryConfig::default()),
        DecoderConfig::default(),
    );

    // Baseline: standalone and 1-word context (`这个`) prefer `人物`.
    assert_eq!(engine.decode_raw("renwu", None).candidates[0].text, "人物");
    assert_eq!(
        engine
            .decode_raw("renwu", Some(("这个", Lang::Zh)))
            .candidates[0]
            .text,
        "人物"
    );

    // 1. Separate word-by-word commits (`完成` Space, `这个` Space) carry 2-word 3-gram context.
    let mut session = Session::new(7);
    for c in "wancheng".chars() {
        session.push_char(c, &engine);
    }
    assert_eq!(
        session.select_highlighted(&mut engine).as_deref(),
        Some("完成")
    );
    for c in "zhege".chars() {
        session.push_char(c, &engine);
    }
    assert_eq!(
        session.select_highlighted(&mut engine).as_deref(),
        Some("这个")
    );
    for c in "renwu".chars() {
        session.push_char(c, &engine);
    }
    assert_eq!(session.candidates()[0].text, "任务");

    // 2. Full Backspace undo after accidentally picking #2 (`人物`) restores BOTH `完成` and `这个`.
    let idx_renwu_person = session
        .candidates()
        .iter()
        .position(|c| c.text == "人物")
        .expect("人物 must be present");
    assert_eq!(
        session
            .select_global(idx_renwu_person, &mut engine)
            .as_deref(),
        Some("人物")
    );
    assert_eq!(
        session.on_committed_backspace(2, &mut engine).as_deref(),
        Some("人物")
    );
    for c in "renwu".chars() {
        session.push_char(c, &engine);
    }
    assert_eq!(session.candidates()[0].text, "任务");
    session.clear();

    // 3. Partial selection (`完成` committed earlier + `这个` locked mid-composition) preserves 3-gram.
    session.reset_context(&mut engine);
    for c in "wancheng".chars() {
        session.push_char(c, &engine);
    }
    assert_eq!(
        session.select_highlighted(&mut engine).as_deref(),
        Some("完成")
    );
    for c in "zhegerenwu".chars() {
        session.push_char(c, &engine);
    }
    let idx_zhege = session
        .candidates()
        .iter()
        .position(|c| c.text == "这个")
        .expect("这个 prefix must be present");
    assert!(session.select_global(idx_zhege, &mut engine).is_none());
    assert_eq!(session.candidates()[0].text, "任务");
    assert_eq!(
        session.select_highlighted(&mut engine).as_deref(),
        Some("这个任务")
    );

    // 4. Partial Backspace deleting `任务` from `这个任务` aligns back to `["完成", "这个"]`.
    assert_eq!(
        session.on_committed_backspace(2, &mut engine).as_deref(),
        Some("这个任务")
    );
    for c in "renwu".chars() {
        session.push_char(c, &engine);
    }
    assert_eq!(session.candidates()[0].text, "任务");

    // 5. `reset_context` clears both history slots back to baseline (`人物`).
    session.clear();
    session.reset_context(&mut engine);
    for c in "renwu".chars() {
        session.push_char(c, &engine);
    }
    assert_eq!(session.candidates()[0].text, "人物");
}

#[test]
fn lowercase_en_prefix_does_not_hijack_chinese_and_keeps_legitimate_en_completions() {
    let zh = build_test_zh_dict_with_flags(
        &[
            ("你", "ni", -5.86),
            ("我", "wo", -5.44),
            ("看", "kan", -6.98),
            ("看看", "kan kan", -8.35),
            ("开口", "kai kou", -9.50),
            ("和", "he", -5.12),
            ("剖", "pou", -13.49),
        ],
        FLAG_LM_CALIBRATED,
    );
    let en = build_test_en_dict(&[
        ("Nikko", -10.30),
        ("Nike", -9.26),
        ("wok", -9.69),
        ("pour", -9.21),
        ("interface", -9.99),
        ("prog", -10.87),
        ("program", -9.64),
        ("hello", -9.35),
        ("hellos", -10.76),
    ]);
    let lm = build_test_lm(
        &[
            ("<unk>", -14.4, 0.0),
            ("你", -5.86, -0.3),
            ("我", -5.44, -0.3),
            ("看", -6.98, -0.3),
            ("看看", -8.35, -0.3),
            ("开口", -9.50, -0.3),
            ("和", -5.12, -0.3),
            ("剖", -13.49, -0.3),
        ],
        &[
            ("你", "看看", -7.30),
            ("你", "看", -5.12),
            ("我", "看", -6.01),
        ],
    );
    let mut engine = Engine::new(
        zh,
        Some(en),
        Some(lm),
        UserMemory::in_memory(MemoryConfig::default()),
        DecoderConfig::default(),
    );

    // 1. Lowercase jianpin / partial-pinyin phrases beat speculative English prefix completions.
    let nikk = engine.decode_raw("nikk", None);
    assert_eq!(nikk.candidates[0].text, "你看看");
    assert_eq!(nikk.candidates[1].text, "Nikko");

    let nik = engine.decode_raw("nik", None);
    assert_eq!(nik.candidates[0].text, "你看");
    assert!(
        !nik.candidates.iter().any(|c| c.text == "Nike"),
        "weak lowercase English prefix must not clutter stronger Chinese match: {:?}",
        nik.candidates.iter().map(|c| &c.text).collect::<Vec<_>>()
    );

    let pou = engine.decode_raw("pou", None);
    assert_eq!(pou.candidates[0].text, "剖");

    // 2. Explicit uppercase and pure-English prefixes keep full completion responsiveness.
    assert_eq!(engine.decode_raw("interf", None).candidates[0].text, "interface");
    assert_eq!(engine.decode_raw("Interf", None).candidates[0].text, "interface");
    let cap_nikk = engine.decode_raw("Nikk", None);
    assert!(
        cap_nikk.candidates.iter().take(2).any(|c| c.text == "Nikko"),
        "explicit uppercase prefix should surface Nikko in top-2: {:?}",
        cap_nikk.candidates.iter().take(4).map(|c| &c.text).collect::<Vec<_>>()
    );

    // 3. Exact English words keep close completions (`prog -> program`) and suppress weak suffixes (`hello`).
    let prog = engine.decode_raw("prog", None);
    assert_eq!(prog.candidates[0].text, "prog");
    assert_eq!(prog.candidates[1].text, "program");

    let hello = engine.decode_raw("hello", None);
    assert_eq!(hello.candidates[0].text, "hello");
    assert!(
        !hello.candidates.iter().any(|c| c.text == "hellos"),
        "weak plural suffix should stay filtered behind exact hello"
    );

    // 4. Exact English Rank-1 preserves genuine primary Chinese full-span sentence (`wok -> 我看`)
    //    and user-learned `Nikko` on `nikk` still preserves `你看看` instead of evicting it.
    let wok = engine.decode_raw("wok", None);
    assert_eq!(wok.candidates[0].text, "wok");
    assert!(
        wok.candidates.iter().any(|c| c.text == "我看"),
        "English Rank-1 must not evict genuine Chinese full-span sentence: {:?}",
        wok.candidates.iter().map(|c| &c.text).collect::<Vec<_>>()
    );

    let mut session = Session::new(7);
    for c in "nikk".chars() {
        session.push_char(c, &engine);
    }
    assert_eq!(session.select_global(1, &mut engine).as_deref(), Some("Nikko"));
    let nikk_after_learn = engine.decode_raw("nikk", None);
    assert_eq!(nikk_after_learn.candidates[0].text, "Nikko");
    assert!(
        nikk_after_learn.candidates.iter().any(|c| c.text == "你看看"),
        "learned English prefix Rank-1 must still keep 你看看 reachable: {:?}",
        nikk_after_learn.candidates.iter().map(|c| &c.text).collect::<Vec<_>>()
    );
}

#[test]
fn typed_uppercase_wins_over_lowercase_dict_form_but_not_intrinsic_casing() {
    use mei_core::decoder::LmBackend;
    use std::sync::Arc;

    let zh = build_test_zh_dict_with_flags(
        &[("和", "he", -5.12), ("用", "yong", -6.0), ("写", "xie", -6.2)],
        FLAG_LM_CALIBRATED,
    );
    let en = build_test_en_dict(&[("hello", -9.35), ("rust", -9.30), ("GitHub", -9.52)]);
    let mut engine = Engine::new(
        zh,
        Some(en),
        None,
        UserMemory::in_memory(MemoryConfig::default()),
        DecoderConfig::default(),
    );
    // Align synthetic neural LM strongly toward lowercase `"rust"` -> `"写"` (`r -> u`, `t -> 写`)
    // so `Neural` backend exercises real lowercase character preference while still honoring
    // explicit user `Shift` casing on uncased lemmas (`HELLO`, `Rust`, `yongRUSTxie`).
    engine.set_neural_lm(Some(Arc::new(build_test_neural_gguf(("r", "u")))));

    for backend in [LmBackend::Ngram, LmBackend::Neural] {
        engine.set_lm_backend(backend);
        assert_eq!(engine.lm_backend(), backend);

        // Lowercase dictionary forms yield to the user's explicit casing (standalone & mid-sentence).
        assert_eq!(engine.decode_raw("Hello", None).candidates[0].text, "Hello");
        assert_eq!(engine.decode_raw("HELLO", None).candidates[0].text, "HELLO");
        assert_eq!(engine.decode_raw("Rust", None).candidates[0].text, "Rust");
        assert_eq!(engine.decode_raw("RUST", None).candidates[0].text, "RUST");
        assert_eq!(engine.decode_raw("hello", None).candidates[0].text, "hello");
        assert_eq!(
            engine.decode_raw("yongRUSTxie", None).candidates[0].text,
            "用RUST写"
        );

        // Intrinsically cased brand forms keep priority over approximate typed casing.
        assert_eq!(engine.decode_raw("Github", None).candidates[0].text, "GitHub");
        assert_eq!(engine.decode_raw("github", None).candidates[0].text, "GitHub");
    }
}

fn build_test_neural_gguf(preferred_pair: (&str, &str)) -> mei_core::neural::NeuralLm {
    let out = build_test_neural_gguf_bytes(preferred_pair);
    mei_core::neural::NeuralLm::from_bytes(&out).expect("valid test NeuralLm")
}

fn build_test_neural_gguf_bytes(preferred_pair: (&str, &str)) -> Vec<u8> {
    let mut tokens: Vec<String> = vec![
        "<unk>".into(),
        "<s>".into(),
        "</s>".into(),
        "<pad>".into(),
    ];
    let mut types: Vec<i32> = vec![2, 3, 3, 3];
    for b in 0..=255u8 {
        tokens.push(format!("<0x{b:02X}>"));
        types.push(6);
    }
    let extra = [
        "\u{2581}", "完", "成", "任", "务", "人", "物", "银", "行", "隐", "形", "你", "好", "的",
        "胡", "满", "誓", "师", "他", "它", "她", "谁", "说", "税", "睡", "着", "呢", "水", "镇",
        "圳", "非", "常", "爱", "改", "，", "。", "用", "写", "r", "u", "s", "t", "R", "U", "S",
        "T", "G", "i", "H", "b",
    ];
    for ch in extra {
        tokens.push(ch.into());
        types.push(1);
    }
    let n_vocab = tokens.len();
    let n_embd = 64usize;
    let n_ff = 64usize;

    let tok_idx = |s: &str| tokens.iter().position(|t| t == s).unwrap();
    let pref_b = tok_idx(preferred_pair.1);
    let bank_b = tok_idx("行");

    let push_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };
    let push_kv_str = |buf: &mut Vec<u8>, k: &str, v: &str| {
        push_str(buf, k);
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(buf, v);
    };
    let push_kv_u32 = |buf: &mut Vec<u8>, k: &str, v: u32| {
        push_str(buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    };
    let push_kv_f32 = |buf: &mut Vec<u8>, k: &str, v: f32| {
        push_str(buf, k);
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    };

    // Zero attention/FFN projections so residual stream equals `token_embd[cur]`, and align
    // `token_embd` rows so `preferred_pair.0 -> preferred_pair.1` and `"银" -> "行"` have strong logits.
    let pref_a = tok_idx(preferred_pair.0);
    let bank_a = tok_idx("银");
    let mut emb = vec![0.0f32; n_vocab * n_embd];
    for t in 0..n_vocab {
        emb[t * n_embd + (t % 48)] = 0.25;
    }
    for c in 48..56 {
        emb[pref_a * n_embd + c] = 0.45;
        emb[pref_b * n_embd + c] = 0.45;
    }
    for c in 56..64 {
        emb[bank_a * n_embd + c] = 0.55;
        emb[bank_b * n_embd + c] = 0.55;
    }

    let f32_bytes = |vals: &[f32]| -> Vec<u8> {
        let mut b = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b
    };

    let ones_embd = f32_bytes(&[1.0f32; 64]);
    let ones_hd = f32_bytes(&[1.0f32; 32]);
    let zero_ee = f32_bytes(&[0.0f32; 64 * 64]);
    let zero_ke = f32_bytes(&[0.0f32; 32 * 64]);
    let zero_fe = f32_bytes(&[0.0f32; 64 * 64]);

    let tensors: Vec<(&str, Vec<u64>, Vec<u8>)> = vec![
        ("token_embd.weight", vec![n_embd as u64, n_vocab as u64], f32_bytes(&emb)),
        ("output_norm.weight", vec![n_embd as u64], ones_embd.clone()),
        ("blk.0.attn_norm.weight", vec![n_embd as u64], ones_embd.clone()),
        ("blk.0.attn_q.weight", vec![n_embd as u64, n_embd as u64], zero_ee.clone()),
        ("blk.0.attn_k.weight", vec![n_embd as u64, 32], zero_ke.clone()),
        ("blk.0.attn_v.weight", vec![n_embd as u64, 32], zero_ke),
        ("blk.0.attn_q_norm.weight", vec![32], ones_hd.clone()),
        ("blk.0.attn_k_norm.weight", vec![32], ones_hd),
        ("blk.0.attn_output.weight", vec![n_embd as u64, n_embd as u64], zero_ee),
        ("blk.0.ffn_norm.weight", vec![n_embd as u64], ones_embd),
        ("blk.0.ffn_gate.weight", vec![n_embd as u64, n_ff as u64], zero_fe.clone()),
        ("blk.0.ffn_up.weight", vec![n_embd as u64, n_ff as u64], zero_fe.clone()),
        ("blk.0.ffn_down.weight", vec![n_ff as u64, n_embd as u64], zero_fe),
    ];

    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&14u64.to_le_bytes());

    push_kv_str(&mut out, "general.architecture", "qwen3");
    push_kv_u32(&mut out, "qwen3.block_count", 1);
    push_kv_u32(&mut out, "qwen3.embedding_length", n_embd as u32);
    push_kv_u32(&mut out, "qwen3.feed_forward_length", n_ff as u32);
    push_kv_u32(&mut out, "qwen3.attention.head_count", 2);
    push_kv_u32(&mut out, "qwen3.attention.head_count_kv", 1);
    push_kv_u32(&mut out, "qwen3.attention.key_length", 32);
    push_kv_u32(&mut out, "qwen3.context_length", 256);
    push_kv_f32(&mut out, "qwen3.rope.freq_base", 10_000.0);
    push_kv_f32(&mut out, "qwen3.attention.layer_norm_rms_epsilon", 1e-6);
    push_kv_u32(&mut out, "tokenizer.ggml.bos_token_id", 1);
    push_kv_u32(&mut out, "tokenizer.ggml.eos_token_id", 2);

    push_str(&mut out, "tokenizer.ggml.tokens");
    out.extend_from_slice(&9u32.to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());
    out.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
    for t in &tokens {
        push_str(&mut out, t);
    }

    push_str(&mut out, "tokenizer.ggml.token_type");
    out.extend_from_slice(&9u32.to_le_bytes());
    out.extend_from_slice(&5u32.to_le_bytes());
    out.extend_from_slice(&(types.len() as u64).to_le_bytes());
    for &ty in &types {
        out.extend_from_slice(&ty.to_le_bytes());
    }

    let mut data_blob = Vec::new();
    for (name, dims, raw) in &tensors {
        while !data_blob.len().is_multiple_of(32) {
            data_blob.push(0);
        }
        let rel_off = data_blob.len() as u64;
        data_blob.extend_from_slice(raw);
        push_str(&mut out, name);
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&rel_off.to_le_bytes());
    }
    while !out.len().is_multiple_of(32) {
        out.push(0);
    }
    out.extend_from_slice(&data_blob);
    out
}

#[test]
fn configurable_neural_lm_switches_backend_guards_polyphone_and_tracks_rolling_context() {
    use mei_core::decoder::LmBackend;
    use std::sync::Arc;

    let zh = build_test_zh_dict_with_flags(
        &[
            ("人物", "ren wu", -7.0),
            ("任务", "ren wu", -7.6),
            ("完成", "wan cheng", -6.0),
            ("隐形", "yin xing", -10.5),
            ("银行", "yin hang", -7.0),
            ("银", "yin", -10.6),
            ("行", "xing", -6.5),
            ("行", "hang", -8.8),
            ("处", "chu", -8.0),
            ("处", "cu", -8.0),
            ("你好", "ni hao", -6.0),
        ],
        FLAG_LM_CALIBRATED,
    );
    let mut cfg = DecoderConfig {
        include_trace: true,
        ..Default::default()
    };
    assert_eq!(cfg.lm_backend, LmBackend::Ngram);
    cfg.lm_backend = LmBackend::Ngram;

    let mut engine = Engine::new(
        zh,
        None,
        None,
        UserMemory::in_memory(MemoryConfig::default()),
        cfg,
    );
    engine.set_neural_lm(Some(Arc::new(build_test_neural_gguf(("任", "务")))));

    // 1. Default Ngram backend prefers higher static prior `"人物"`.
    assert_eq!(engine.lm_backend(), LmBackend::Ngram);
    assert_eq!(engine.decode_raw("renwu", None).candidates[0].text, "人物");

    // 2. Switching to Neural backend flips Rank 1 to `"任务"` and preserves exact trace additivity.
    engine.set_lm_backend(LmBackend::Neural);
    assert_eq!(engine.lm_backend(), LmBackend::Neural);
    let renwu = engine.decode_raw_with_context("renwu", &[], "已经完成，");
    assert_eq!(renwu.candidates[0].text, "任务");
    let trace_sum: f32 = renwu.top_trace.iter().map(|s| s.step_total).sum();
    assert!((trace_sum - renwu.candidates[0].score).abs() < 1e-4);

    // 3. Cross-boundary polyphone guard + equal-probability polyphone marginalization (`-ln 2`)
    //    when `StaticLm` is `None`, plus strict cache-state determinism across dirty `NEURAL_KV_WS`.
    let yinxing = engine.decode_raw("yinxing", None);
    assert_eq!(
        yinxing.candidates[0].text, "隐形",
        "yinxing must not rank wrong-reading 银行 at Top-1: {:?}",
        yinxing.candidates.iter().take(4).map(|c| (&c.text, c.score)).collect::<Vec<_>>()
    );

    // Equal-probability 50%/50% polyphone (`"处"` at `-8.0` and `-8.0`) must recover exact
    // `reading_adj = -ln(2) ≈ -0.6931` in `top_trace` even when `StaticLm` is `None`.
    let chu = engine.decode_raw("chu", None);
    assert_eq!(chu.candidates[0].text, "处");
    assert!(
        (chu.top_trace[0].reading_adj - (-std::f32::consts::LN_2)).abs() < 0.02,
        "expected reading_adj ≈ -ln(2), got {}",
        chu.top_trace[0].reading_adj
    );

    let cold_cands: Vec<(String, u32)> = engine
        .decode_raw_with_context("renwu", &[], "已经完成，")
        .candidates
        .into_iter()
        .map(|c| (c.text, c.score.to_bits()))
        .collect();
    // Pollute thread-local `NEURAL_KV_WS` with unrelated prefixes, then re-decode the exact same query:
    // candidate texts and `f32` scores must be bit-for-bit identical!
    let _ = engine.decode_raw_with_context("nihao", &[], "已经完成，");
    let _ = engine.decode_raw_with_context("yinxing", &[], "");
    let warm_cands: Vec<(String, u32)> = engine
        .decode_raw_with_context("renwu", &[], "已经完成，")
        .candidates
        .into_iter()
        .map(|c| (c.text, c.score.to_bits()))
        .collect();
    assert_eq!(cold_cands, warm_cands, "NEURAL_KV_WS cache state must never alter candidate scores");

    // 4. Rolling `Session::neural_context` across commits, Chinese punctuation, direct chars,
    //    UTF-16 emoji Backspace, clause-aligned sliding window (> 216 chars), and newline reset.
    let mut session = Session::new(7);
    for c in "nihao".chars() {
        session.push_char(c, &engine);
    }
    assert_eq!(session.select_highlighted(&mut engine).as_deref(), Some("你好"));
    assert_eq!(session.neural_context(), "你好");

    session.note_committed_punct("，", &mut engine);
    assert_eq!(session.neural_context(), "你好，");
    session.note_direct_text('3', &mut engine);
    assert_eq!(session.neural_context(), "你好，3");

    // Append a 2-code-unit UTF-16 emoji via punct/symbol path and delete via UTF-16 backspace.
    session.note_committed_punct("😀", &mut engine);
    assert_eq!(session.neural_context(), "你好，3😀");
    session.on_committed_backspace_utf16(2, &mut engine);
    assert_eq!(session.neural_context(), "你好，3");
    session.on_committed_backspace(2, &mut engine);
    assert_eq!(session.neural_context(), "你好");

    // Clause-aligned window trim above 192 chars keeps clean clause suffix within 112..=192 chars.
    for _ in 0..35 {
        session.note_committed_punct("今天天气真好，", &mut engine);
    }
    let ctx_chars = session.neural_context().chars().count();
    assert!(
        (112..=192).contains(&ctx_chars) && session.neural_context().starts_with("今天"),
        "expected clause-aligned trimmed context, got len={ctx_chars}: {:?}",
        session.neural_context()
    );

    // Multi-byte emoji context exceeding 224 byte-fallback tokens (`80 * 4 = 320` tokens) must
    // trim cleanly on a UTF-8 character boundary without feeding orphaned continuation bytes.
    let emoji_ctx = format!("{}已经完成，", "😀".repeat(80));
    let emoji_res = engine.decode_raw_with_context("renwu", &[], &emoji_ctx);
    assert_eq!(emoji_res.candidates[0].text, "任务");

    // Direct newline resets `neural_context`.
    session.note_direct_text('\n', &mut engine);
    assert!(session.neural_context().is_empty());

    // 5. Monotone deep-pagination tail invariant: when > 15 multi-char homophones exist,
    //    static rank 16+ tail words must NEVER leapfrog evaluated top-15 survivors even under
    //    adverse/foreign context.
    let homophones: Vec<(&'static str, &'static str, f32)> = vec![
        ("实力", "shi li", -6.4),
        ("势力", "shi li", -8.6),
        ("视力", "shi li", -9.0),
        ("事例", "shi li", -9.4),
        ("实例", "shi li", -10.5),
        ("示例", "shi li", -10.8),
        ("十里", "shi li", -11.2),
        ("市立", "shi li", -11.5),
        ("失利", "shi li", -11.8),
        ("势利", "shi li", -12.0),
        ("驶离", "shi li", -12.2),
        ("史例", "shi li", -12.5),
        ("实利", "shi li", -12.8),
        ("市里", "shi li", -13.0),
        ("室里", "shi li", -13.2),
        // Give rank-16 `"侍立"` a second reading (`si li = -11.6`) so `reading_adj < -1.8` while
        // its true joint score for `shi li` remains `-13.4 > -13.6` (`"施礼"`): tail capping must
        // NOT double-subtract `reading_adj` and invert `"侍立"` behind `"施礼"`.
        ("侍立", "shi li", -13.4),
        ("侍立", "si li", -11.6),
        ("施礼", "shi li", -13.6),
        ("石砾", "shi li", -13.8),
    ];
    let zh_many = build_test_zh_dict_with_flags(&homophones, FLAG_LM_CALIBRATED);
    let mut eng_many = Engine::new(
        zh_many,
        None,
        None,
        UserMemory::in_memory(MemoryConfig::default()),
        DecoderConfig {
            lm_backend: LmBackend::Neural,
            include_trace: true,
            ..Default::default()
        },
    );
    eng_many.set_neural_lm(Some(Arc::new(build_test_neural_gguf(("任", "务")))));
    let shili = eng_many.decode_raw_with_context("shili", &[], "Error: 404 ");
    let cands: Vec<&str> = shili.candidates.iter().map(|c| c.text.as_str()).collect();
    let pos_top = cands.iter().position(|&t| t == "实力").unwrap();
    let pos_15 = cands.iter().position(|&t| t == "室里").unwrap();
    let pos_16 = cands.iter().position(|&t| t == "侍立").unwrap();
    let pos_17 = cands.iter().position(|&t| t == "施礼").unwrap();
    assert!(
        pos_top < pos_16 && pos_15 < pos_16 && pos_16 < pos_17,
        "truncated tail words must stay strictly after evaluated top-15 in monotone order: {cands:?}"
    );

    // 6. Direct uppercase English in `context_text` (`"AI"`) must set `explicit_en = true`
    //    matching committed `prev_history = &[("AI", Lang::En)]`.
    let from_direct_ctx = eng_many.decode_raw_with_context("shili", &[], "AI");
    let from_prev_hist =
        eng_many.decode_raw_with_context("shili", &[("AI", mei_core::memory::Lang::En)], "AI");
    assert!(
        (from_direct_ctx.top_trace[0].switch_penalty - from_prev_hist.top_trace[0].switch_penalty)
            .abs()
            < 1e-6,
        "direct uppercase context switch_penalty {} != prev_history {}",
        from_direct_ctx.top_trace[0].switch_penalty,
        from_prev_hist.top_trace[0].switch_penalty
    );

    // 7. High-score / user-learned English prefix completion (`"Shilin"`) must enter the neural
    //    rescoring pool by unified `base.total` even when >= 15 Chinese homophones exist on `"shili"`.
    let seg_en = vec![LearnedSegment {
        word: "Shilin".into(),
        lang: mei_core::memory::Lang::En,
        syllables: Vec::new(),
    }];
    for _ in 0..18 {
        eng_many.learn_commit(None, &seg_en, false);
        eng_many.confirm_pending_commit();
    }
    let shili_with_en = eng_many.decode_raw("shili", None);
    assert!(
        shili_with_en.candidates.iter().take(7).any(|c| c.text == "Shilin"),
        "user-learned English prefix completion must not be suppressed by >=15 Zh homophones: {:?}",
        shili_with_en.candidates.iter().take(8).map(|c| (&c.text, c.score)).collect::<Vec<_>>()
    );

    // 8. Non-BMP single-character words (`"𤭢"`, 1 char -> 4 `<0xXX>` byte-fallback tokens)
    //    must enter the multi-token neural evaluation pool (`tok_len >= 2`), never bypassing
    //    `NeuralLm` with raw static unigrams to leapfrog single-token BMP characters.
    let zh_non_bmp = build_test_zh_dict_with_flags(
        &[("你", "cei", -9.0), ("𤭢", "cei", -9.2)],
        FLAG_LM_CALIBRATED,
    );
    let mut eng_non_bmp = Engine::new(
        zh_non_bmp,
        None,
        None,
        UserMemory::in_memory(MemoryConfig::default()),
        DecoderConfig {
            lm_backend: LmBackend::Neural,
            ..Default::default()
        },
    );
    eng_non_bmp.set_neural_lm(Some(Arc::new(build_test_neural_gguf(("任", "务")))));
    let cei = eng_non_bmp.decode_raw_with_context("cei", &[], "Error: 404 ");
    assert_eq!(
        cei.candidates[0].text, "你",
        "4-byte-token non-BMP char must be scored by NeuralLm rather than keeping raw static score: {:?}",
        cei.candidates
    );

    // 9. Cross-language global monotone floor: when 1 high-scoring English word (`"shili"`) +
    //    14 Chinese homophones occupy the top-15 multi-token rescoring pool, a rank-16 truncated
    //    exact English candidate (`"Shili"` learned once) must NEVER leapfrog any evaluated
    //    Chinese survivor (`max_truncated < min_evaluated`).
    let mut eng_cross = Engine::new(
        build_test_zh_dict_with_flags(&homophones[..14], FLAG_LM_CALIBRATED),
        Some(build_test_en_dict(&[("shili", -3.5)])),
        None,
        UserMemory::in_memory(MemoryConfig {
            unigram_prior: 200_000.0,
            ..Default::default()
        }),
        DecoderConfig {
            lm_backend: LmBackend::Neural,
            ..Default::default()
        },
    );
    eng_cross.set_neural_lm(Some(Arc::new(build_test_neural_gguf(("任", "务")))));
    let once_shili = vec![LearnedSegment {
        word: "Shili".into(),
        lang: mei_core::memory::Lang::En,
        syllables: Vec::new(),
    }];
    eng_cross.learn_commit(None, &once_shili, false);
    eng_cross.confirm_pending_commit();
    let cross_res = eng_cross.decode_raw_with_context("shili", &[], "已经完成，");
    let cross_texts: Vec<&str> = cross_res.candidates.iter().map(|c| c.text.as_str()).collect();
    let pos_trunc_en = cross_texts
        .iter()
        .position(|&t| t == "Shili")
        .expect("rank-16 exact En candidate must appear in full candidate list");
    let max_eval_zh_pos = homophones[..14]
        .iter()
        .map(|&(w, _, _)| cross_texts.iter().position(|&t| t == w).unwrap())
        .max()
        .unwrap();
    assert!(
        max_eval_zh_pos < pos_trunc_en,
        "truncated En candidate must rank strictly below all evaluated Zh survivors: {cross_texts:?}"
    );

    // 10. Evaluated 1-token BMP survivors (`"你"` via `root_lp`) + eliminated English prefix
    //     completions (`"shiling"`, `"shiloh"`):
    //     - Eliminated En prefix completions must neither steal any of the 15 exact Zh slots nor
    //       drag down the monotone floor;
    //     - A rank-16 unscored 4-byte-token non-BMP character (`"𬸣"`) must still rank strictly
    //       below EVERY evaluated survivor including 1-token BMP `"你"`.
    let mut zh_with_bmp_and_nonbmp = homophones[..15].to_vec();
    zh_with_bmp_and_nonbmp.push(("你", "shi li", -9.5)); // 1-token BMP char in test GGUF vocab
    zh_with_bmp_and_nonbmp.push(("𬸣", "shi li", -13.5)); // rank-16 4-token non-BMP char
    let mut eng_bmp_floor = Engine::new(
        build_test_zh_dict_with_flags(&zh_with_bmp_and_nonbmp, FLAG_LM_CALIBRATED),
        Some(build_test_en_dict(&[
            ("shiling", -7.0),
            ("shiloh", -7.2),
            ("shilings", -7.4),
        ])),
        None,
        UserMemory::in_memory(MemoryConfig::default()),
        DecoderConfig {
            lm_backend: LmBackend::Neural,
            ..Default::default()
        },
    );
    eng_bmp_floor.set_neural_lm(Some(Arc::new(build_test_neural_gguf(("任", "务")))));
    let bmp_res = eng_bmp_floor.decode_raw_with_context("shili", &[], "已经完成，");
    let bmp_texts: Vec<&str> = bmp_res.candidates.iter().map(|c| c.text.as_str()).collect();
    let pos_ni = bmp_texts.iter().position(|&t| t == "你").unwrap();
    let pos_15_zh = bmp_texts.iter().position(|&t| t == "室里").unwrap();
    let pos_non_bmp = bmp_texts.iter().position(|&t| t == "𬸣").unwrap();
    assert!(
        pos_ni < pos_non_bmp && pos_15_zh < pos_non_bmp,
        "rank-16 unscored 4-token non-BMP char must stay strictly below all 1-token and multi-token evaluated survivors: {bmp_texts:?}"
    );

    // 11. Transient / corrupt lazy `neural_model_path` failure must preserve `has_neural_lm() == true`
    //     so replacing `zh_neural.gguf` in-place succeeds on the next retry without restarting.
    let tmp_gguf =
        std::env::temp_dir().join(format!("mei_lazy_retry_{}.gguf", std::process::id()));
    std::fs::write(&tmp_gguf, b"CORRUPT_HEADER").unwrap();
    let mut eng_retry = Engine::new(
        build_test_zh_dict_with_flags(&[("你好", "ni hao", -6.0)], FLAG_LM_CALIBRATED),
        None,
        None,
        UserMemory::in_memory(MemoryConfig::default()),
        DecoderConfig::default(),
    );
    eng_retry.set_neural_model_path(Some(tmp_gguf.clone()));
    assert!(eng_retry.has_neural_lm());
    assert!(eng_retry.try_set_lm_backend(LmBackend::Neural).is_err());
    assert_eq!(eng_retry.lm_backend(), LmBackend::Ngram);
    assert!(
        eng_retry.has_neural_lm(),
        "failed lazy open must keep neural_model_path registered for retry"
    );
    let _ = std::fs::remove_file(&tmp_gguf);
}

#[test]
fn pure_neural_decoder_ignores_static_lm_bit_identically_and_decodes_multiword_sentences() {
    use mei_core::decoder::LmBackend;
    use std::sync::Arc;

    let dict_entries = [
        ("你好", "ni hao", -7.5),
        ("完成", "wan cheng", -6.5),
        ("人物", "ren wu", -6.8),
        ("任务", "ren wu", -9.2),
        ("隐形", "yin xing", -10.5),
        ("银行", "yin hang", -7.0),
        ("银", "yin", -9.5),
        ("行", "xing", -6.5),
        ("行", "hang", -8.8),
        ("的", "de", -3.1),
        ("用", "yong", -6.0),
        ("写", "xie", -6.2),
    ];
    let en_entries = [("rust", -9.3), ("de", -6.5)];

    // Adversarial 3-gram `StaticLm` heavily favoring `"完成" -> "人物"` (`-0.2`) and penalizing `"任务"` (`-19.0`).
    let adversarial_lm = build_test_lm(
        &[
            ("你好", -7.0, -0.3),
            ("完成", -6.0, -0.2),
            ("人物", -4.0, -0.2),
            ("任务", -19.0, -1.5),
            ("隐形", -15.0, -0.5),
            ("银", -5.0, -0.1),
            ("行", -5.0, -0.1),
            ("的", -12.0, -0.5),
        ],
        &[("完成", "人物", -0.2), ("银", "行", -0.2)],
    );

    let neural_lm = Arc::new(build_test_neural_gguf(("任", "务")));
    let neural_cfg = DecoderConfig {
        lm_backend: LmBackend::Neural,
        include_trace: true,
        ..Default::default()
    };

    let mut eng_zero_ngram = Engine::new(
        build_test_zh_dict_with_flags(&dict_entries, FLAG_LM_CALIBRATED),
        Some(build_test_en_dict(&en_entries)),
        None,
        UserMemory::in_memory(MemoryConfig::default()),
        neural_cfg.clone(),
    );
    eng_zero_ngram.set_neural_lm(Some(Arc::clone(&neural_lm)));

    let mut eng_with_ngram = Engine::new(
        build_test_zh_dict_with_flags(&dict_entries, FLAG_LM_CALIBRATED),
        Some(build_test_en_dict(&en_entries)),
        Some(adversarial_lm),
        UserMemory::in_memory(MemoryConfig::default()),
        neural_cfg,
    );
    eng_with_ngram.set_neural_lm(Some(neural_lm));

    // Confirm adversarial `StaticLm` picks `"完成人物"` when switched to `Ngram`.
    eng_with_ngram.set_lm_backend(LmBackend::Ngram);
    assert_eq!(
        eng_with_ngram.decode_raw("wanchengrenwu", None).candidates[0].text,
        "完成人物"
    );
    eng_with_ngram.set_lm_backend(LmBackend::Neural);

    // 1. Multi-word pure-neural byte-synchronous decoding picks `"完成任务"` / `"你好完成任务"`,
    //    guards `"yinxing -> 隐形"` (while allowing `"yinhang -> 银行"`), and ranks empty-context
    //    `"de -> 的"` ahead of English `"de"`.
    assert_eq!(
        eng_zero_ngram.decode_raw("wanchengrenwu", None).candidates[0].text,
        "完成任务"
    );
    assert_eq!(
        eng_zero_ngram
            .decode_raw_with_context("nihaowanchengrenwu", &[], "今天，")
            .candidates[0]
            .text,
        "你好完成任务"
    );
    assert_eq!(eng_zero_ngram.decode_raw("yinhang", None).candidates[0].text, "银行");
    assert_eq!(eng_zero_ngram.decode_raw("yinxing", None).candidates[0].text, "隐形");
    assert_eq!(eng_zero_ngram.decode_raw("de", None).candidates[0].text, "的");

    // 2. Complete `StaticLm` independence: `lm = None` and `lm = Some(adversarial_lm)` produce
    //    100% bit-for-bit identical candidates and traces in `LmBackend::Neural` mode.
    for (input, ctx) in [
        ("wanchengrenwu", ""),
        ("nihaowanchengrenwu", "已经完成，"),
        ("renwu", "已经完成，"),
        ("yinxing", ""),
        ("yongRUSTxie", ""),
        ("de", ""),
    ] {
        let r_none = eng_zero_ngram.decode_raw_with_context(input, &[], ctx);
        let r_some = eng_with_ngram.decode_raw_with_context(input, &[], ctx);
        let c_none: Vec<(&str, u32)> = r_none
            .candidates
            .iter()
            .map(|c| (c.text.as_str(), c.score.to_bits()))
            .collect();
        let c_some: Vec<(&str, u32)> = r_some
            .candidates
            .iter()
            .map(|c| (c.text.as_str(), c.score.to_bits()))
            .collect();
        assert_eq!(
            c_none, c_some,
            "StaticLm presence must have zero effect on LmBackend::Neural for ({input:?}, {ctx:?})"
        );
        let t_none: Vec<(&str, u32)> = r_none
            .top_trace
            .iter()
            .map(|t| (t.text.as_str(), t.step_total.to_bits()))
            .collect();
        let t_some: Vec<(&str, u32)> = r_some
            .top_trace
            .iter()
            .map(|t| (t.text.as_str(), t.step_total.to_bits()))
            .collect();
        assert_eq!(t_none, t_some);
    }

    // 3. Leading apostrophe `'wancheng` and exact multi-word Chinese syllable splits (`hu + man`)
    //    competing against a high-unigram single English word (`"human"`) must never be dropped.
    assert_eq!(
        eng_zero_ngram.decode_raw("'wancheng", None).candidates[0].text,
        "完成"
    );
    let mut eng_human = Engine::new(
        build_test_zh_dict_with_flags(
            &[("胡", "hu", -7.5), ("满", "man", -7.8)],
            FLAG_LM_CALIBRATED,
        ),
        Some(build_test_en_dict(&[
            ("human", -3.0),
            ("humanity", -5.0),
        ])),
        None,
        UserMemory::in_memory(MemoryConfig::default()),
        DecoderConfig {
            lm_backend: LmBackend::Neural,
            ..Default::default()
        },
    );
    eng_human.set_neural_lm(Some(Arc::new(build_test_neural_gguf(("胡", "满")))));
    let human_res = eng_human.decode_raw_with_context("human", &[], "胡");
    assert!(
        human_res.candidates.iter().any(|c| c.text == "胡满"),
        "exact 0-penalty Zh syllable boundary must not be pruned by single En word: {:?}",
        human_res.candidates.iter().map(|c| &c.text).collect::<Vec<_>>()
    );

    // 4. Contextual PMI wakeup: a static rank-16+ homophone (`"誓师"`) whose 1st BMP character is
    //    primed by context (`PMI >= 1.5`) enters neural evaluation and surfaces in top candidates,
    //    while unprimed rank-17+ tail words stay monotonically ordered at the tail.
    let shili_deep: Vec<(&str, &str, f32)> = vec![
        ("实力", "shi li", -6.4),
        ("势力", "shi li", -8.6),
        ("视力", "shi li", -9.0),
        ("事例", "shi li", -9.4),
        ("实例", "shi li", -10.5),
        ("示例", "shi li", -10.8),
        ("十里", "shi li", -11.2),
        ("市立", "shi li", -11.5),
        ("失利", "shi li", -11.8),
        ("势利", "shi li", -12.0),
        ("驶离", "shi li", -12.2),
        ("史例", "shi li", -12.5),
        ("实利", "shi li", -12.8),
        ("市里", "shi li", -13.0),
        ("室里", "shi li", -13.2),
        ("誓师", "shi li", -13.6), // rank-16, 1st char `"誓"` primed by context `"成"`
        ("施礼", "shi li", -13.8), // rank-17, unprimed
    ];
    let mut eng_pmi = Engine::new(
        build_test_zh_dict_with_flags(&shili_deep, FLAG_LM_CALIBRATED),
        None,
        None,
        UserMemory::in_memory(MemoryConfig::default()),
        DecoderConfig {
            lm_backend: LmBackend::Neural,
            ..Default::default()
        },
    );
    eng_pmi.set_neural_lm(Some(Arc::new(build_test_neural_gguf(("成", "誓")))));
    let pmi_res = eng_pmi.decode_raw_with_context("shili", &[], "成");
    assert_eq!(
        pmi_res.candidates[0].text, "誓师",
        "context-primed rank-16 homophone must wake up via 1st-char PMI: {:?}",
        pmi_res.candidates.iter().take(5).map(|c| (&c.text, c.score)).collect::<Vec<_>>()
    );

    // 5. Multi-beam (`他/它/她`) + shared-first-char homophones (`水*` vs polyphone `睡着[shui zhe]`):
    //    appending `"ne"` (`"tashuizhe"` -> `"tashuizhene"`) must NOT starve `"睡着"` behind
    //    4-beam Cartesian copies of `"水镇/水圳/水准"`.
    let shui_entries: Vec<(&str, &str, f32)> = vec![
        ("他", "ta", -5.2),
        ("它", "ta", -5.6),
        ("她", "ta", -5.7),
        ("踏", "ta", -8.0),
        ("呢", "ne", -6.1),
        ("俄", "e", -9.0),
        ("恩", "en", -8.5),
        ("谁", "shui", -5.8),
        ("说", "shui", -6.1),
        ("水", "shui", -6.5),
        ("税", "shui", -7.2),
        ("睡", "shui", -9.1),
        ("着呢", "zhe ne", -8.8),
        ("睡着", "shui zhe", -10.3),
        ("睡着", "shui zhao", -8.6), // gives `[shui zhe]` a real polyphone `reading_adj ≈ -1.87`
        ("水镇", "shui zhen", -13.8),
        ("水圳", "shui zhen", -16.5),
        ("水准", "shui zhun", -11.5),
        ("水质", "shui zhi", -11.2),
        ("水中", "shui zhong", -11.0),
        ("水煮", "shui zhu", -12.0),
        ("水珠", "shui zhu", -12.3),
        ("非常", "fei chang", -5.5),
        ("爱", "ai", -6.8),
        ("改", "gai", -8.2),
    ];
    let mut eng_sleep = Engine::new(
        build_test_zh_dict_with_flags(&shui_entries, FLAG_LM_CALIBRATED),
        None,
        None,
        UserMemory::in_memory(MemoryConfig::default()),
        DecoderConfig {
            lm_backend: LmBackend::Neural,
            ..Default::default()
        },
    );
    eng_sleep.set_neural_lm(Some(Arc::new(build_test_neural_gguf(("睡", "着")))));
    let sleep_res = eng_sleep.decode_raw("tashuizhene", None);
    assert!(
        sleep_res.candidates[0].text.ends_with("睡着呢"),
        "expected *睡着呢 at Top-1 without beam*edge starvation, got {:?}",
        sleep_res.candidates.iter().take(5).map(|c| (&c.text, c.score)).collect::<Vec<_>>()
    );

    // Mid-sentence single-fault typo (`feichanggaita` -> `非常[feichangg, -3.2] + 爱 + 他`)
    // must not be pruned by an accidental `0.0`-penalty exact parse (`非常 + 改 + 他`).
    eng_sleep.set_neural_lm(Some(Arc::new(build_test_neural_gguf(("常", "爱")))));
    let typo_mid = eng_sleep.decode_raw("feichanggaita", None);
    assert_eq!(
        typo_mid.candidates[0].text,
        "非常爱他",
        "single mid-sentence typo boundary must survive phonetic pruning against accidental exact parse: {:?}",
        typo_mid.candidates.iter().take(5).map(|c| (&c.text, c.score)).collect::<Vec<_>>()
    );

    // 6. `load_engine` with `initial_lm_backend: LmBackend::Neural` and a real on-disk
    //    `zh_neural.gguf` returns a ready `Neural` engine out-of-the-box while deferring
    //    `zh_lm.meilm`, loads `zh_lm.meilm` on demand upon `try_set_lm_backend(Ngram)`, and
    //    propagates `FormatError` if `zh_lm.meilm` is corrupt.
    let tmp_dir =
        std::env::temp_dir().join(format!("mei_lazy_static_lm_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let zh_img = serialize_image(
        MAGIC_ZH_DICT,
        FLAG_LM_CALIBRATED,
        &[
            bytemuck::cast_slice(&[
                ZhTrieNode {
                    syllable_id: 0,
                    postings_len: 0,
                    children_len: 1,
                    _pad: 0,
                    children_off: 1,
                    postings_off: 0,
                },
                ZhTrieNode {
                    syllable_id: parse_pinyin_sequence("de").unwrap()[0].0,
                    postings_len: 1,
                    children_len: 0,
                    _pad: 0,
                    children_off: 2,
                    postings_off: 0,
                },
            ]),
            bytemuck::cast_slice(&[Posting {
                str_off: 0,
                str_len: "的".len() as u16,
                log_prob_q: quantize_ln(-3.1),
            }]),
            "的".as_bytes(),
            &[],
            &[],
        ],
    );
    std::fs::write(tmp_dir.join("zh_sys.meidict"), zh_img).unwrap();
    let lm_img = serialize_image(
        MAGIC_LM,
        0,
        &[
            bytemuck::cast_slice(&[hash_word("的")]),
            bytemuck::cast_slice(&[LmUnigram {
                log_prob_q: quantize_ln(-3.1),
                backoff_q: 0,
            }]),
            &[],
            &[],
            &[],
            &[],
        ],
    );
    std::fs::write(tmp_dir.join("zh_lm.meilm"), &lm_img).unwrap();
    std::fs::write(
        tmp_dir.join("zh_neural.gguf"),
        build_test_neural_gguf_bytes(("任", "务")),
    )
    .unwrap();

    let (mut loaded_eng, skipped) = mei_core::loader::load_engine(&mei_core::loader::EngineFiles {
        data_dir: &tmp_dir,
        wal: None,
        ext_dicts: &[],
        neural_model: None,
        initial_lm_backend: LmBackend::Neural,
    })
    .unwrap();
    assert!(skipped.is_empty());
    assert_eq!(loaded_eng.lm_backend(), LmBackend::Neural);
    assert!(loaded_eng.neural_lm.is_some());
    assert!(
        loaded_eng.lm.is_none() && loaded_eng.has_static_lm(),
        "initial_lm_backend=Neural must defer zh_lm.meilm loading while ready to decode"
    );
    assert_eq!(loaded_eng.decode_raw("de", None).candidates[0].text, "的");

    loaded_eng.try_set_lm_backend(LmBackend::Ngram).unwrap();
    assert_eq!(loaded_eng.lm_backend(), LmBackend::Ngram);
    assert!(
        loaded_eng.lm.is_some(),
        "switching to Ngram must materialize deferred zh_lm.meilm on demand"
    );

    // Corrupt `zh_lm.meilm`: switching from Neural to Ngram must surface `Err`, never swallow it.
    std::fs::write(tmp_dir.join("zh_lm.meilm"), b"CORRUPT_MEILM").unwrap();
    let (mut corrupt_lm_eng, _) = mei_core::loader::load_engine(&mei_core::loader::EngineFiles {
        data_dir: &tmp_dir,
        wal: None,
        ext_dicts: &[],
        neural_model: None,
        initial_lm_backend: LmBackend::Neural,
    })
    .unwrap();
    assert!(corrupt_lm_eng.try_set_lm_backend(LmBackend::Ngram).is_err());

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
