//! Behavioral integration tests for `mei-core` covering decoding, polyphone Bayes
//! correction, fuzzy pinyin, typo repair, mixed ZH-EN code-switching, user memory,
//! and partial-commit sessions — using only public APIs.

use mei_core::decoder::DecoderConfig;
use mei_core::dict::{EnDict, ZhDict};
use mei_core::format::{
    en_char_to_bit, hash_word, quantize_ln, serialize_image, EnTrieNode, InitialEntry, LmUnigram,
    Posting, ZhTrieNode, MAGIC_EN_DICT, MAGIC_LM, MAGIC_ZH_DICT,
};
use mei_core::lm::StaticLm;
use mei_core::memory::{MemoryConfig, UserMemory};
use mei_core::session::{Engine, Session};
use mei_core::syllable::{pack_syllable_initials, parse_pinyin_sequence, FuzzyFlags, SyllableId, SyllableRange};
use std::collections::{BTreeMap, HashMap};

/// Minimal test builder for `ZhDict` images so `mei-core` tests remain self-contained.
fn build_test_zh_dict(entries: &[(&str, &str, f32)]) -> ZhDict {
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
        0,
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

    let mut b_list: Vec<(u64, i16)> = bigrams
        .iter()
        .map(|&(w1, w2, lp)| {
            let k = ((id_map[w1] as u64) << 32) | (id_map[w2] as u64);
            (k, quantize_ln(lp))
        })
        .collect();
    b_list.sort_by_key(|x| x.0);
    let b_keys: Vec<u64> = b_list.iter().map(|x| x.0).collect();
    let b_probs: Vec<i16> = b_list.iter().map(|x| x.1).collect();

    let bytes = serialize_image(
        MAGIC_LM,
        0,
        &[
            bytemuck::cast_slice(&u_hashes),
            bytemuck::cast_slice(&u_entries),
            bytemuck::cast_slice(&b_keys),
            bytemuck::cast_slice(&b_probs),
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

    // Mixed ZH-EN sentence wins cleanly with auto-spacing.
    let res = engine.decode_raw("yongrustxieyigeshurufa", None);
    assert_eq!(res.candidates[0].text, "用 Rust 写一个输入法");

    // Pure Chinese must NOT be fragmented by short English words ("me", "is", "hi").
    let guard = engine.decode_raw("womeishi", None);
    assert_eq!(guard.candidates[0].text, "我没事");

    // Explicit uppercase TitleCase ("Go") + digit/symbol anchored ("win11", "utf-8").
    assert_eq!(engine.decode_raw("xueGoyuyan", None).candidates[0].text, "学 Go 语言");
    assert_eq!(engine.decode_raw("shengjidaowin11", None).candidates[0].text, "升级到 win11");
    assert_eq!(engine.decode_raw("zhichiutf-8bianma", None).candidates[0].text, "支持 UTF-8 编码");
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
    engine.memory.forget_word("隐形");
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

    // B2: Multi-segment candidate followed by extra unconsumed char (`woxihuan` not in fixture,
    // use `womeishi'` or `zhongguorenmin` -> select multi-segment prefix, then Backspace must
    // unlock the entire step cleanly without duplicating segments).
    for c in "yongrustxie".chars() {
        session.push_char(c, &engine);
    }
    // Lock "用" then unlock via Backspace -> remaining must return to full input.
    let idx = session.candidates().iter().position(|c| c.text == "用").unwrap();
    assert!(session.select_global(idx, &mut engine).is_none());
    session.backspace(&engine);
    assert_eq!(session.remaining_input(), "yongrustxie");
    assert_eq!(session.locked_text(true), "");

    // M4: Multi-segment sentence cannot be tombstoned directly (returns None);
    // single-word candidate CAN be forgotten.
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
    assert_eq!(reopened.zh_unigram_boost(&syls, "梅数"), 0.0);
    assert_eq!(reopened.bigram_boost("梅数", "引擎"), 0.0);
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
