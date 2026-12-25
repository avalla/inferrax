//! Bounded prompt lookup. Predictions are hints, never authoritative tokens.

pub(crate) fn digit_ids(tokenizer: &tokenizers::Tokenizer, vocab: u32) -> Option<[i32; 10]> {
    let encoded = tokenizer.encode("0123456789", false).ok()?;
    let ids: [u32; 10] = encoded.get_ids().try_into().ok()?;
    for (i, &id) in ids.iter().enumerate() {
        if id >= vocab || ids[..i].contains(&id) || tokenizer.token_to_id(&i.to_string()) != Some(id) {
            return None;
        }
    }
    Some(ids.map(|id| id as i32))
}

// For tokenizers that split digits, a changing field can span a different
// number of tokens on each repetition. Match three complete fields separated
// by the same literal tokens. Never infer the digit alphabet from ID order.
fn counters(mut ids: &[i32], digits: &[i32; 10], cap: usize) -> Option<Vec<i32>> {
    let end = ids.iter().rev().take(33).position(|id| digits.contains(id))?;
    if end == 0 { return None; }
    let separator = &ids[ids.len() - end..];
    let mut values = [0i64; 3];
    for value in &mut values {
        ids = ids.strip_suffix(separator)?;
        let length = ids.iter().rev().take(20).take_while(|id| digits.contains(id)).count();
        if !(1..=19).contains(&length) { return None; }
        let (prefix, field) = ids.split_at(ids.len() - length);
        if length > 1 && field[0] == digits[0] { return None; }
        for id in field {
            let digit = digits.iter().position(|d| d == id)? as i64;
            *value = value.checked_mul(10)?.checked_add(digit)?;
        }
        ids = prefix;
    }
    let [mut last, middle, first] = values;
    let step = last - middle;
    if step != middle - first || step == 0 { return None; }
    let mut out = Vec::with_capacity(cap);
    while out.len() < cap {
        let Some(next) = last.checked_add(step).filter(|&n| n >= 0) else { break };
        let field = next.to_string();
        let tokens = field.bytes().map(|b| digits[usize::from(b - b'0')]);
        out.extend(tokens.chain(separator.iter().copied()).take(cap - out.len()));
        last = next;
    }
    Some(out)
}

pub(crate) fn propose(history: &[i32], new: &[i32], cap: usize, vocab: u32, digits: Option<&[i32; 10]>) -> Vec<i32> {
    let tail = &history[history.len().saturating_sub(512)..];
    let mut ids = Vec::with_capacity(tail.len() + new.len() + cap);
    ids.extend_from_slice(tail);
    ids.extend_from_slice(new);
    let n = ids.len();
    if let Some(fields) = digits.and_then(|d| counters(&ids, d, cap)) { return fields; }
    // Repeated spans can contain changing fields. Require the same signed
    // difference in every column over three consecutive spans. Constant
    // columns include ordinary repetitions (e.g. indentation or a delimiter).
    for period in 1..=(n / 3).min(32) {
        let last = n - period;
        if !(last..n).all(|i| ids[i] - ids[i-period] == ids[i-period] - ids[i-2*period]) {
            continue;
        }
        for i in last..last + cap {
            let Some(token) = ids[i].checked_add(ids[i] - ids[i-period]) else { break };
            if token < 0 || token as u32 >= vocab { break; }
            ids.push(token);
        }
        return ids.split_off(n);
    }
    // Prefer the longest matching suffix, breaking ties by recency. A copy
    // may overlap its source, so repeated short phrases can fill the window.
    for len in (3..=n.saturating_sub(1).min(32)).rev() {
        if let Some(start) = ids[..n-1].windows(len).rposition(|w| w == &ids[n-len..]) {
            for i in start+len..start+len+cap { ids.push(ids[i]); }
            return ids.split_off(n);
        }
    }
    Vec::new()
}

#[cfg(test)]
mod tests {
    fn propose(history: &[i32], new: &[i32], cap: usize, vocab: u32) -> Vec<i32> {
        super::propose(history, new, cap, vocab, None)
    }

    #[test]
    fn extends_decimal_fields_across_carries_with_noncontiguous_digit_ids() {
        // Tokenized counters 95 / 97 / 99, ending partway through the separator.
        let digits = [14, 8, 24, 6, 11, 12, 21, 13, 1, 26];
        let history = [27, 26, 12, 3, 5, 26, 13, 3, 5, 26, 26, 3];
        // 101, separator, 103. Cap cuts the last field in the middle.
        let expected = [digits[1], digits[0], digits[1], 3, 5, digits[1], digits[0]];
        assert_eq!(super::propose(&history, &[5], 7, 32, Some(&digits)), expected);
        assert!(propose(&history, &[5], 7, 32).is_empty());
    }

    #[test]
    fn decimal_fields_require_literal_delimiters_and_checked_nonnegative_steps() {
        let digits = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        let fields = |ids: &[i32]| super::counters(ids, &digits, 8);
        assert_eq!(fields(&[1, 2, 10, 8, 10, 4, 10]).unwrap(), [0, 10]);
        assert_eq!(fields(&[6, 10, 4, 11, 2, 10]), None);
        assert_eq!(fields(&[6, 10, 4, 10, 1, 10]), None);
        assert_eq!(fields(&[6, 10, 4, 10, 2]), None);
        assert_eq!(fields(&[0, 6, 10, 0, 4, 10, 0, 2, 10]), None);
        let mut overflow = vec![9; 19];
        overflow.push(10);
        assert_eq!(fields(&overflow), None);
    }

    #[test]
    fn copies_a_prior_continuation_and_overlaps_repeated_patterns() {
        assert_eq!(propose(&[7, 9, 8, 3, 5, 6, 7], &[9, 8], 5, 32), [3, 5, 6, 7, 9]);
        assert_eq!(propose(&[4, 5, 4, 5, 4], &[5], 5, 32), [4, 5, 4, 5, 4]);
        assert!(propose(&[4, 7, 2, 1], &[6], 5, 32).is_empty());
    }

    #[test]
    fn detects_periodic_changes_only_after_two_equal_strides_and_stays_in_range() {
        let history = [51, 2, 7, 89, 46, 2, 14, 89, 41, 2, 21];
        assert_eq!(propose(&history, &[89], 7, 92), [36, 2, 28, 89, 31, 2, 35]);
        assert_eq!(propose(&[1, 4, 7], &[10], 4, 16), [13]);
        assert!(propose(&[6, 4], &[2], 0, 7).is_empty());
        assert!(propose(&[i32::MAX - 2, i32::MAX - 1], &[i32::MAX], 4, i32::MAX as u32 + 1).is_empty());
        assert!(propose(&[7, 4], &[1], 4, 9).is_empty());
    }
}
