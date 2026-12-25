//! Adaptive prompt lookup for one greedy Qwen4 text sequence. No draft
//! checkpoint or independent KV cache. The target verifies every proposal.
use super::{Decoder, State};
use crate::scheduler::lookahead;

const HISTORY: usize = 512;

pub struct PromptLookup {
    history: Vec<i32>,
    digits: Option<[i32; 10]>,
    max: usize,
    depth: usize,
    cooldown: usize,
    pub proposed: usize,
    pub submitted: usize,
    pub accepted: usize,
    pub replayed: usize,
    pub windows: usize,
}

impl Decoder<'_> {
    /// Initialize once per prompt. Pass the first generated ID as the first
    /// pending input to PromptLookup::step.
    pub fn prompt_lookup(&mut self, prompt: &[u32], tok: &tokenizers::Tokenizer, max: usize)
        -> Result<PromptLookup, String>
    {
        if !(1..=15).contains(&max) || !matches!(self.state, State::Qwen4(_)) || !self.can_verify() {
            return Err("--lookahead requires resident Qwen4 attention and 1..15 drafts".into());
        }
        let mut lookup = PromptLookup::new(max);
        lookup.digits = lookahead::digit_ids(tok, self.vocab as u32);
        lookup.remember(prompt);
        Ok(lookup)
    }
}

impl PromptLookup {
    fn new(max: usize) -> Self {
        Self {
            history: Vec::with_capacity(HISTORY), digits: None, max, depth: max.min(2),
            cooldown: 0, proposed: 0, submitted: 0, accepted: 0, replayed: 0, windows: 0,
        }
    }

    fn remember(&mut self, ids: &[u32]) {
        let ids = &ids[ids.len().saturating_sub(HISTORY)..];
        let discard = (self.history.len() + ids.len()).saturating_sub(HISTORY);
        self.history.drain(..discard);
        self.history.extend(ids.iter().map(|&x| x as i32));
    }

    fn capacity(&mut self, remaining: usize, context: usize) -> usize {
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return 0;
        }
        // The known input consumes a position. The bonus/correction token
        // consumes output capacity but remains pending for the next step.
        self.depth.min(remaining.saturating_sub(1)).min(context.saturating_sub(1))
    }

    fn record(&mut self, proposed: usize, submitted: usize, accepted: usize, replayed: usize) {
        self.windows += 1;
        self.proposed += proposed;
        self.submitted += submitted;
        self.accepted += accepted;
        self.replayed += replayed;
        if submitted == 0 || accepted == 0 {
            self.depth = 1;
            self.cooldown = if submitted == 0 { 32 } else { 4 };
        } else if accepted == submitted && replayed == 0 {
            self.depth = (self.depth + 1).min(self.max);
        } else {
            self.depth = accepted.min(self.max);
        }
    }

    /// The caller must stop on EOS. No EOS is permitted inside the draft,
    /// so only the last target-selected token can terminate the response.
    pub fn step(&mut self, decoder: &mut Decoder<'_>, input: u32, remaining: usize)
        -> Result<Vec<u32>, String>
    {
        if remaining == 0 { return Err("no output budget".into()); }
        let pos = decoder.position().ok_or("invalid decoder position")?;
        let cap = self.capacity(remaining, decoder.context_limit().saturating_sub(pos));
        let mut window = vec![input];
        if cap > 0 {
            let hints = lookahead::propose(&self.history, &[input as i32], cap,
                decoder.vocab_size() as u32, self.digits.as_ref());
            window.extend(hints.into_iter().map(|id| id as u32)
                .take_while(|&id| !decoder.checkpoint.is_eos(id)));
        }
        let ids = if window.len() == 1 {
            vec![decoder.greedy(&[input])?]
        } else {
            let (ids, submitted, replayed) = Decoder::verify_chunks(&mut [(decoder, &window)])
                .pop().ok_or("missing verification result")??;
            if ids.is_empty() || ids.len() > window.len() { return Err("invalid verification result".into()); }
            self.record(window.len() - 1, submitted, ids.len() - 1, replayed);
            ids
        };
        self.remember(&[input]);
        self.remember(&ids[..ids.len() - 1]);
        Ok(ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_history_and_bonus_reservation() {
        let mut p = PromptLookup::new(4);
        p.remember(&(0..5000).collect::<Vec<_>>());
        p.remember(&[5000]);
        assert_eq!(p.history.len(), HISTORY);
        assert_eq!(p.history[0], 4489);
        assert_eq!(p.history[511], 5000);
        assert_eq!(p.capacity(1, 100), 0);
        assert_eq!(p.capacity(100, 1), 0);
        assert_eq!(p.capacity(2, 20), 1);
        assert_eq!(p.capacity(20, 2), 1);
    }

    #[test]
    fn adapt_to_rejections_and_scratch_exhaustion() {
        let mut p = PromptLookup::new(3);
        p.record(2, 2, 2, 0);
        assert_eq!(p.capacity(10, 10), 3);
        p.record(3, 3, 0, 1);
        for _ in 0..4 { assert_eq!(p.capacity(10, 10), 0); }
        assert_eq!(p.capacity(10, 10), 1);
        p.record(1, 0, 0, 0);
        assert_eq!((p.proposed, p.submitted, p.accepted, p.replayed), (6, 5, 2, 1));
        for _ in 0..32 { assert_eq!(p.capacity(10, 10), 0); }
        assert_eq!(p.capacity(10, 10), 1);
    }
}
