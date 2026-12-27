//! Verify or regenerate `tests/*.json` against independent Rust
//! implementations (`tiktoken-rs` and Hugging Face `tokenizers`). Never imports bloodtok.
//!
//! Usage:
//!   cargo run --release --bin reference           # verify checked-in fixtures
//!   cargo run --release --bin reference -- --update

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tiktoken_rs::{CoreBPE, cl100k_base, o200k_base, p50k_base, p50k_edit, r50k_base};
use tokenizers::{DecodeOptions, EncodeOptions, Tokenizer};
use unicode_normalization::UnicodeNormalization;

const CORPORA: [&str; 4] = ["english.txt", "agentic-swe.txt", "russian.txt", "chinese.txt"];

const EDGE_CASES: &[&str] = &[
    "", " ", "  ", "   ", "\n", "\r\n", "\r\n\r\n", "   \n   ", "   a", "   a   ", "a   b",
    "a\t\tb\r\nc", "hello world", "Hello, World!",
    "don't won't I've we'll they're he'd I'm",
    "DON'T WON'T I'VE WE'LL THEY'RE HE'D I'M",
    "Don't Can't 's 't 're 've 'm 'll 'd 'S 'T 'RE 'VE 'M 'LL 'D",
    "1 12 123 1234 12345 123456 1234567890 3.14159 -42 +0xFF",
    "CamelCase PascalCase XMLHttpRequest iPhone getURL2Id HTTPServer2",
    "foo_bar_baz __init__ a->b a::b x+=1 // comment\n/* block */\n",
    "https://github.com/anomalyco/blood/blob/dev/README.md?a=1&b=2#top",
    "a/b/c///d\n/e\r\n/f",
    " !\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~",
    "Привет, мир! Как дела? Ёжик съел ещё этих мягких французских булок, да выпей чаю.",
    "ПРОПИСНЫЕ Слова СмешанныйРегистр ёлка ЁЛКА 12345",
    "東京タワーと京都の寺院。人工智能与机器学习。한국어 테스트입니다.",
    " 亚洲AV", "无码AV", " 天天中彩票APP", "亚洲AV", "A\u{0301}B", "A\u{0301}Ba", "\u{0301}AB",
    "مرحبا بالعالم ١٢٣٤ שלום עולם नमस्ते दुनिया e\u{0301} a\u{0308}",
    "🚀🔥🩸⚡👨\u{200d}👩\u{200d}👧\u{200d}👦🇺🇸✨🎉",
    "{\"key\": \"value\", \"nums\": [1, 22, 333, 4444], \"nested\": {\"ok\": true, \"nil\": null}}",
    "<|endoftext|>hello<|endoftext|>",
    "prefix <|fim_prefix|> mid <|fim_middle|> suf <|fim_suffix|> <|endofprompt|>",
    "<|endoftex <|endoftext|><|endofprompt|>",
    "\x00\x01\x02\x07\x08\x0b\x0c\x1f\x7f",
];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Example {
    text: String,
    ids: Vec<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    decoded: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ordinary: Option<Vec<u32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    special_only: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Corpus {
    file: String,
    count: usize,
    digest: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Golden {
    path: String,
    size: u32,
    digest: String,
    corpora: Vec<Corpus>,
    examples: Vec<Example>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct PairModel {
    source: String,
    examples: Vec<Example>,
}

#[derive(Debug, Deserialize)]
struct AddedTokenInfo {
    id: u32,
    content: String,
    special: bool,
}

#[derive(Debug, Deserialize)]
struct HfMeta {
    #[serde(default)]
    added_tokens: Vec<AddedTokenInfo>,
}

trait ReferenceModel {
    fn size(&self) -> u32;
    fn decode_id(&self, tid: u32) -> Option<Vec<u8>>;
    fn encode(&self, text: &str) -> Result<Vec<u32>>;
    fn encode_ordinary(&self, text: &str) -> Result<Vec<u32>>;
    fn decode(&self, ids: &[u32]) -> Result<String>;
    fn is_special_only(&self, _text: &str) -> bool { false }
    fn extra_texts(&self, _name: &str) -> Vec<String> { Vec::new() }
}

struct TiktokenRef {
    bpe: CoreBPE,
    size: u32,
}

impl ReferenceModel for TiktokenRef {
    fn size(&self) -> u32 { self.size }
    fn decode_id(&self, tid: u32) -> Option<Vec<u8>> { self.bpe.decode_bytes(&[tid]).ok() }
    fn encode(&self, text: &str) -> Result<Vec<u32>> { Ok(self.bpe.encode_with_special_tokens(text)) }
    fn encode_ordinary(&self, text: &str) -> Result<Vec<u32>> { Ok(self.bpe.encode_ordinary(text)) }
    fn decode(&self, ids: &[u32]) -> Result<String> {
        Ok(String::from_utf8_lossy(&self.bpe.decode_bytes(ids)?).into_owned())
    }
}

struct HfRef {
    tok: Tokenizer,
    size: u32,
    raw: HashMap<u32, Vec<u8>>,
    added: Vec<AddedTokenInfo>,
}

fn hf_from_str(json: &str) -> Result<Tokenizer> {
    tokenizers::from_str(json).map_err(|e| anyhow::anyhow!("{e}"))
}

fn hf_encode(tok: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    Ok(tok.encode(text, &EncodeOptions::no_specials()).wait().map_err(|e| anyhow::anyhow!("{e}"))?[0].ids().to_vec())
}

fn hf_decode(tok: &Tokenizer, ids: &[u32]) -> Result<String> {
    tok.decode(ids, &DecodeOptions::keep_specials()).map_err(|e| anyhow::anyhow!("{e}"))
}

impl HfRef {
    fn load(path: &Path) -> Result<Self> {
        let raw_json = fs::read_to_string(path)?;
        let meta: HfMeta = serde_json::from_str(&raw_json)?;
        let tok = hf_from_str(&raw_json)?;

        let visible: HashSet<u8> = (33..127).chain(161..173).chain(174..=255).collect();
        let mut inverse: HashMap<char, u8> = visible.iter().map(|&b| (char::from(b), b)).collect();
        let mut hidden_idx = 0u32;
        for b in 0u8..=255 {
            if !visible.contains(&b) {
                inverse.insert(char::from_u32(256 + hidden_idx).unwrap(), b);
                hidden_idx += 1;
            }
        }
        let added_ids: HashSet<u32> = meta.added_tokens.iter().map(|t| t.id).collect();
        let mut raw = HashMap::new();
        let mut max_id = 0u32;
        for (token, id) in tok.get_vocab(true) {
            max_id = max_id.max(id);
            let bytes = if added_ids.contains(&id) {
                token.into_bytes()
            } else {
                token.chars().map(|ch| {
                    inverse.get(&ch).copied().with_context(|| format!("unexpected char {ch:?} in token {id}"))
                }).collect::<Result<Vec<u8>>>()?
            };
            raw.insert(id, bytes);
        }
        Ok(Self { tok, size: max_id + 1, raw, added: meta.added_tokens })
    }
}

impl ReferenceModel for HfRef {
    fn size(&self) -> u32 { self.size }
    fn decode_id(&self, tid: u32) -> Option<Vec<u8>> { self.raw.get(&tid).cloned() }
    fn encode(&self, text: &str) -> Result<Vec<u32>> { hf_encode(&self.tok, text) }
    fn encode_ordinary(&self, text: &str) -> Result<Vec<u32>> { hf_encode(&self.tok, text) }
    fn decode(&self, ids: &[u32]) -> Result<String> { hf_decode(&self.tok, ids) }
    fn is_special_only(&self, text: &str) -> bool {
        self.added.iter().any(|t| t.special && text.contains(&t.content))
    }
    fn extra_texts(&self, name: &str) -> Vec<String> {
        let mut extra: Vec<String> = self.added.iter().map(|t| format!("x{}{}y", t.content, t.content)).collect();
        if name == "qwen2.5" {
            let decomposed: Vec<String> = (0u32..=0x10_FFFF)
                .filter_map(char::from_u32)
                .filter_map(|c| {
                    let s = c.to_string();
                    let nfd: String = s.nfd().collect();
                    (nfd != s).then_some(nfd)
                })
                .collect();
            extra.extend(decomposed.chunks(128).map(|chunk| chunk.join(" ")));
        }
        extra
    }
}

fn hex_sha256(hasher: Sha256) -> String {
    let mut s = String::with_capacity(64);
    for b in hasher.finalize() {
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn hash_u32s(ids: &[u32]) -> String {
    let mut hasher = Sha256::new();
    for &id in ids {
        hasher.update(id.to_le_bytes());
    }
    hex_sha256(hasher)
}

fn vocab_digest(model: &dyn ReferenceModel) -> Result<String> {
    let mut hasher = Sha256::new();
    for tid in 0..model.size() {
        let Some(raw) = model.decode_id(tid) else {
            hasher.update([0xFF; 4]);
            continue;
        };
        hasher.update((raw.len() as u32).to_le_bytes());
        hasher.update(&raw);
        let Ok(text) = std::str::from_utf8(&raw) else { continue };
        let ids = model.encode_ordinary(text)?;
        hasher.update((ids.len() as u32).to_le_bytes());
        for id in ids {
            hasher.update(id.to_le_bytes());
        }
    }
    Ok(hex_sha256(hasher))
}

fn load_model(name: &str, path: &str, root: &Path) -> Result<Box<dyn ReferenceModel>> {
    if path.ends_with(".json") {
        return Ok(Box::new(HfRef::load(&root.join("data/vocabs").join(path))?));
    }
    let (bpe, size) = match name {
        "cl100k_base" => (cl100k_base()?, 100_277),
        "o200k_base" => (o200k_base()?, 200_019),
        "r50k_base" => (r50k_base()?, 50_257),
        "p50k_base" => (p50k_base()?, 50_281),
        "p50k_edit" => (p50k_edit()?, 50_284),
        other => bail!("unknown encoding {other}"),
    };
    Ok(Box::new(TiktokenRef { bpe, size }))
}

fn eval_example(model: &dyn ReferenceModel, text: &str) -> Result<Example> {
    let ids = model.encode(text)?;
    let decoded = model.decode(&ids)?;
    let special_only = model.is_special_only(text);
    let ordinary = if special_only {
        None
    } else {
        let ord = model.encode_ordinary(text)?;
        (ord != ids).then_some(ord)
    };
    Ok(Example {
        text: text.to_string(),
        ids,
        decoded: (decoded != text).then_some(decoded),
        ordinary,
        special_only: special_only.then_some(true),
    })
}

fn eval_corpora(model: &dyn ReferenceModel, root: &Path, files: &[&str]) -> Result<Vec<Corpus>> {
    files.iter().map(|&file| {
        let text = fs::read_to_string(root.join("data/corpora").join(file))?;
        let ids = model.encode_ordinary(&text)?;
        Ok(Corpus { file: file.to_string(), count: ids.len(), digest: hash_u32s(&ids) })
    }).collect()
}

fn verify_golden(name: &str, expected_path: &str, model: &dyn ReferenceModel, root: &Path, golden: &Golden) -> Result<()> {
    if golden.path != expected_path {
        bail!("{name}: path {:?} != {:?}", golden.path, expected_path);
    }
    if golden.size != model.size() {
        bail!("{name}: size {} != {}", golden.size, model.size());
    }
    let digest = vocab_digest(model)?;
    if digest != golden.digest {
        bail!("{name}: vocab digest {digest} != {}", golden.digest);
    }
    let files: Vec<&str> = golden.corpora.iter().map(|c| c.file.as_str()).collect();
    let actual_corpora = eval_corpora(model, root, &files)?;
    if actual_corpora != golden.corpora {
        bail!("{name}: corpora mismatch");
    }
    for (idx, ex) in golden.examples.iter().enumerate() {
        let got = eval_example(model, &ex.text)?;
        if got != *ex {
            bail!("{name}: example #{idx} mismatch for {:?}", ex.text);
        }
    }
    Ok(())
}

fn generate_cases() -> Vec<String> {
    let mut out: Vec<String> = EDGE_CASES.iter().map(|s| (*s).to_string()).collect();
    out.extend([format!("{}end", " ".repeat(128)), "a".repeat(200), "Привет".repeat(50), "0123456789".repeat(25)]);
    out.extend((1..18).map(|n| "0".repeat(n)));
    for s in [
        "rer", "'rer", "today\n ", "today\n \n", "today\n  \n", " \u{0085}0", "👍", "\u{FFFD}",
        "请考试我的软件！12345", "goodbye world", "hello <|endoftext|>",
        "<|endoftext|> hello <|fim_prefix|>", "<|endoftext|> hello <|fim_prefix|> there <|fim_middle|>",
        "a\u{0301}b", "A\u{0301}B\u{0301}c", "e\u{0301}", "A\u{030a}\u{0301}",
        "a\u{0315}\u{0300}", "\u{1100}\u{1161}\u{11a8}", "Å", "각",
    ] {
        out.push(s.to_string());
    }
    for prefix in ["", " "] {
        for suffix in ["", " ", "  "] {
            out.push(format!("{prefix}hello{suffix}"));
        }
    }
    for n in [0usize, 1, 2, 7, 8, 15, 16, 31, 32, 63, 64, 65, 127, 128, 4095, 4096, 4097] {
        for unit in ["a", " ", "!", "ab"] {
            out.push(unit.repeat(n)[..n].to_string());
        }
        out.push(format!("{} 世界\r\nDon't", "x".repeat(n)));
    }
    for n in [31, 32, 33, 63, 64, 65] {
        for transition in ["'re1234", "  \r\nЖ", "!中42"] {
            out.push(format!("{}{transition}{}", "a".repeat(n), " xyz".repeat(18)));
        }
    }
    let parts = ["a", "AAA", "b", "7", "0123", "'s", " ", "\t", "\r", "\n", "!", "Ж", "中", "🐍", "é", "한", "\0"];
    let mut state: u64 = 1729;
    let mut next_u64 = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for _ in 0..256 {
        let count = 1 + (next_u64() as usize % 64);
        out.push((0..count).map(|_| parts[next_u64() as usize % parts.len()]).collect());
    }
    out
}

fn build_pairs(fixtures: &Path) -> Result<Vec<PairModel>> {
    let mini: serde_json::Value = serde_json::from_str(&fs::read_to_string(fixtures.join("mini.json"))?)?;
    let mut base = mini.clone();
    let vocab = base["model"]["vocab"].as_object_mut().context("model.vocab")?;
    for (k, v) in [("bc", 261), ("ab", 262), ("abc", 263)] {
        vocab.insert(k.into(), serde_json::json!(v));
    }
    base["normalizer"] = serde_json::json!({"type": "NFC"});
    base["added_tokens"][0]["normalized"] = serde_json::json!(false);
    let template = base["added_tokens"][0].clone();
    let added = base["added_tokens"].as_array_mut().context("added_tokens")?;
    for (i, content) in ["<tool>", "<tool>end"].into_iter().enumerate() {
        let mut item = template.clone();
        item["content"] = serde_json::json!(content);
        item["id"] = serde_json::json!(265 + i);
        item["special"] = serde_json::json!(false);
        added.push(item);
    }
    let texts = [
        "abc".into(), "aa".into(), "ab".into(), "abc".repeat(22),
        "abc abc abc abc abc".into(), "x<tool>end<tool>y".into(), "abc<tool>e\u{0301}".into(),
    ];
    let merge_sets = [
        serde_json::json!(["a b", "b c"]),
        serde_json::json!([["b", "c"], ["a", "b"], ["ab", "c"]]),
        serde_json::json!([]),
    ];
    let mut normalized = base.clone();
    for (i, content) in ["<e\u{0301}>", "<é>end", "x<tool>"].into_iter().enumerate() {
        let mut item = template.clone();
        item["content"] = serde_json::json!(content);
        item["id"] = serde_json::json!(267 + i);
        item["special"] = serde_json::json!(false);
        item["normalized"] = serde_json::json!(true);
        normalized["added_tokens"].as_array_mut().unwrap().push(item);
    }
    let normalized_texts = [
        "<e\u{0301}>", "<é>end", "x<tool>", "x<tool>end<e\u{0301}>end", "<é><é>end",
    ].map(str::to_string);
    let mut models = merge_sets.into_iter().map(|merges| {
        let mut model = base.clone();
        model["model"]["merges"] = merges;
        (model, texts.as_slice())
    }).collect::<Vec<_>>();
    normalized["model"]["merges"] = serde_json::json!([]);
    models.push((normalized, normalized_texts.as_slice()));
    // A lower-rank neighbour can appear between repeated occurrences of a pair.
    let mut reordered = base.clone();
    reordered["model"]["vocab"]["aba"] = serde_json::json!(900);
    reordered["model"]["merges"] = serde_json::json!(["ab a", "a b"]);
    let repeated = [4, 8, 9, 23, 24, 25, 26, 64].map(|n| "ab".repeat(32)[..n].to_string());
    models.push((reordered, repeated.as_slice()));

    let mut direct = base.clone();
    direct["model"]["ignore_merges"] = serde_json::json!(true);
    direct["model"]["merges"] = serde_json::json!([]);
    let direct_texts = ["abc".to_string(), "a".repeat(32), "a".repeat(33)];
    models.push((direct, direct_texts.as_slice()));

    let mut shared = base.clone();
    shared["model"]["dropout"] = serde_json::json!(0.0);
    shared["model"]["unk_token"] = serde_json::json!("<unused>");
    shared["model"]["byte_fallback"] = serde_json::json!(true);
    shared["model"]["merges"] = serde_json::json!(["a b", "b c", "a b"]);
    for (text, id) in [("ab", 262), ("a", 97), ("bc", 800), ("<new>", 900)] {
        let mut token = template.clone();
        token["content"] = serde_json::json!(text);
        token["special"] = serde_json::json!(false);
        token["id"] = serde_json::json!(id);
        shared["added_tokens"].as_array_mut().unwrap().push(token);
    }
    let shared_texts = ["aba", "a", "ab", "bc", "<new>abc"].map(str::to_string);
    models.push((shared, shared_texts.as_slice()));

    let mut duplicate = base.clone();
    duplicate["model"]["merges"] = serde_json::json!(["a b", "b c", "a b"]);
    let duplicate_texts = ["abc".to_string(), "abc".repeat(12)];
    models.push((duplicate, duplicate_texts.as_slice()));

    let mut flags = base.clone();
    flags["added_tokens"].as_array_mut().unwrap().push(serde_json::json!({
        "content":"<tag>", "id":999, "normalized":true, "special":false,
        "single_word":true, "lstrip":true, "rstrip":true
    }));
    let flag_texts = [" <tag>  ", "x<tag>", "<tag>中", "_<tag>", "Ж<tag>", "x  <tag>\u{3000}!", "<tag> <tag>", "<tag>\u{301}", "<tag>\u{200d}"].map(str::to_string);
    models.push((flags, flag_texts.as_slice()));

    // The model's byte spelling takes precedence when decoding shared IDs.
    let mut space = mini.clone();
    let mut ordinary = template.clone();
    ordinary["special"] = serde_json::json!(false);
    ordinary["content"] = serde_json::json!("Ġ");
    ordinary["id"] = serde_json::json!(32);
    space["added_tokens"].as_array_mut().unwrap().push(ordinary.clone());
    let space_texts = ["hello world", "Ġ", "a Ġ a"].map(str::to_string);
    models.push((space, space_texts.as_slice()));

    // The first new ID in this sparse vocabulary is also the model ID of aa.
    let sparse_texts = ["aaaa", "<new>", "aa<new>aa"].map(str::to_string);
    for (first, second, control) in [("aa", "<new>", false), ("<new>", "aa", false), ("<new>", "aa", true)] {
        let mut sparse = mini.clone();
        sparse["model"]["vocab"]["aa"] = serde_json::json!(262);
        for (i, content) in [first, second].into_iter().enumerate() {
            let mut item = ordinary.clone();
            item["content"] = serde_json::json!(content);
            item["id"] = serde_json::json!(60000 + i);
            item["control"] = serde_json::json!(control && i == 1);
            sparse["added_tokens"].as_array_mut().unwrap().push(item);
        }
        models.push((sparse, sparse_texts.as_slice()));
    }

    models.into_iter().map(|(model, texts)| {
        let source = serde_json::to_string(&model)?;
        let tok = hf_from_str(&source)?;
        let examples = texts.iter().map(|text| {
            let ids = hf_encode(&tok, text)?;
            let decoded = hf_decode(&tok, &ids)?;
            Ok(Example { text: text.clone(), ids, decoded: Some(decoded), ordinary: None, special_only: None })
        }).collect::<Result<Vec<_>>>()?;
        Ok(PairModel { source, examples })
    }).collect()
}

fn verify_pairs(models: &[PairModel]) -> Result<()> {
    for (m, model) in models.iter().enumerate() {
        let tok = hf_from_str(&model.source)?;
        for (e, ex) in model.examples.iter().enumerate() {
            let ids = hf_encode(&tok, &ex.text)?;
            let decoded = hf_decode(&tok, &ids)?;
            if ids != ex.ids || decoded != ex.decoded.as_deref().unwrap_or(&ex.text) {
                bail!("pairs[{m}][{e}] mismatch for {:?}", ex.text);
            }
        }
    }
    Ok(())
}

fn write_fixture<T: Serialize>(path: &Path, data: &T) -> Result<()> {
    let compact = serde_json::to_string(data)?;
    fs::write(path, format!("{}\n", compact.replace("{\"text\":", "\n{\"text\":")))?;
    Ok(())
}

fn main() -> Result<()> {
    let update = std::env::args().skip(1).any(|a| a == "--update");
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().to_path_buf();
    let tests = root.join("tests");
    let models = [
        ("cl100k_base", "cl100k_base.tiktoken"),
        ("o200k_base", "o200k_base.tiktoken"),
        ("r50k_base", "r50k_base.tiktoken"),
        ("p50k_base", "p50k_base.tiktoken"),
        ("p50k_edit", "p50k_base.tiktoken"),
        ("gpt2", "gpt2_tokenizer.json"),
        ("qwen2.5", "qwen25_tokenizer.json"),
    ];

    if update {
        let base_texts = generate_cases();
        write_fixture(&tests.join("pairs.json"), &build_pairs(&tests)?)?;
        println!("pairs updated");
        for (name, path) in models {
            let model = load_model(name, path, &root)?;
            let mut texts = base_texts.clone();
            texts.extend(model.extra_texts(name));
            let golden = Golden {
                path: path.to_string(),
                size: model.size(),
                digest: vocab_digest(&*model)?,
                corpora: eval_corpora(&*model, &root, &CORPORA)?,
                examples: texts.iter().map(|t| eval_example(&*model, t)).collect::<Result<Vec<_>>>()?,
            };
            write_fixture(&tests.join(format!("{name}.json")), &golden)?;
            println!("{name} updated");
        }
    } else {
        let pairs: Vec<PairModel> = serde_json::from_str(&fs::read_to_string(tests.join("pairs.json"))?)?;
        verify_pairs(&pairs)?;
        println!("pairs verified");
        for (name, path) in models {
            let golden: Golden = serde_json::from_str(&fs::read_to_string(tests.join(format!("{name}.json")))?)?;
            let model = load_model(name, path, &root)?;
            verify_golden(name, path, &*model, &root, &golden)?;
            println!("{name} verified");
        }
    }
    Ok(())
}
