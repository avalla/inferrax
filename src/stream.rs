//! Incremental decoding shared by TTY output, chat and SSE. Keep the
//! tokenizer's context window between calls without borrowing it for the
//! entire lifetime of a server request.
use tokenizers::{Tokenizer, tokenizer::step_decode_stream};

#[derive(Default)]
pub struct TokenStream {
    ids: Vec<u32>,
    prefix: String,
    prefix_index: usize,
}

impl TokenStream {
    /// Special tokens are kept for the chat parser (tool and thinking tags).
    pub fn push(&mut self, tok: &Tokenizer, id: u32) -> Result<Option<String>, String> {
        step_decode_stream(&**tok, vec![id], false, &mut self.ids, &mut self.prefix, &mut self.prefix_index)
            .map_err(|e| format!("decoding token {id}: {e}"))
    }

    /// Flush any incomplete UTF-8 suffix exactly once, including a literal
    /// replacement character at EOF. Never index a string at an unchecked byte.
    pub fn finish(&mut self, tok: &Tokenizer) -> Result<String, String> {
        let pending = std::mem::take(self);
        if pending.ids.is_empty() { return Ok(String::new()); }
        let text = tok.decode(&pending.ids, false).map_err(|e| format!("decoding tail: {e}"))?;
        text.strip_prefix(pending.prefix.as_str()).map(str::to_owned)
            .ok_or_else(|| "tokenizer rewrote the emitted prefix".to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_utf8_and_truncated_tail_match_one_shot_decoding() {
        let tok = Tokenizer::from_bytes(serde_json::to_vec(&serde_json::json!({
            "version": "1.0",
            "model": {"type":"WordLevel", "vocab":{"a":0,"Ã":1,"©":2,"[UNK]":3}, "unk_token":"[UNK]"},
            "decoder": {"type":"ByteLevel", "add_prefix_space":false, "trim_offsets":true, "use_regex":true}
        })).unwrap()).unwrap();
        let mut stream = TokenStream::default();
        for ids in [&[0, 1, 2, 0][..], &[0, 1], &[1, 2], &[]] {
            let mut out = String::new();
            for &id in ids {
                if let Some(piece) = stream.push(&tok, id).unwrap() {
                    assert!(!piece.ends_with('\u{FFFD}'));
                    out.push_str(&piece);
                }
            }
            out.push_str(&stream.finish(&tok).unwrap());
            assert_eq!(out, tok.decode(ids, false).unwrap());
            assert!(stream.finish(&tok).unwrap().is_empty());
        }
        for _ in 0..4096 {
            assert_eq!(stream.push(&tok, 0).unwrap().as_deref(), Some("a"));
            assert!(stream.ids.len() <= 2);
        }
    }
}
