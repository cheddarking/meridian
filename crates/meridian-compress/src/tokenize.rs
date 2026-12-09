//! Fast ASCII tokenizer matching Python regex `[a-z0-9_]+` and stopword filter.

const STOPWORDS: [&str; 31] = [
    "a", "about", "an", "and", "are", "as", "at", "be", "by", "can", "for", "from", "here", "how",
    "in", "into", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was", "what", "when",
    "with", "you", "your",
];

#[inline]
pub fn is_stopword(tok: &str) -> bool {
    STOPWORDS.binary_search(&tok).is_ok()
}

/// Extract lowercase ASCII `[a-z0-9_]+` tokens into `out` reusing allocation.
#[inline]
pub fn tokenize_into(text: &str, out: &mut Vec<String>) {
    out.clear();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && !(bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let start = i;
        while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
        }
        let slice = std::str::from_utf8(&bytes[start..i]).unwrap_or("");
        out.push(slice.to_ascii_lowercase());
    }
}

/// Strip `https://{domain}` or `http://{domain}` URL prefix cleanly.
pub fn strip_url_prefix<'a>(url: &'a str, domain: &str) -> &'a str {
    if let Some(rest) = url.strip_prefix("https://") {
        if let Some(path) = rest.strip_prefix(domain) {
            return path;
        }
    } else if let Some(rest) = url.strip_prefix("http://") {
        if let Some(path) = rest.strip_prefix(domain) {
            return path;
        }
    }
    url
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenize_and_stopwords_match_spec() {
        let mut toks = Vec::new();
        tokenize_into("Hello, Epoll_Wait77! The 10GbE test-run.", &mut toks);
        assert_eq!(toks, vec!["hello", "epoll_wait77", "the", "10gbe", "test", "run"]);
        assert!(is_stopword("the"));
        assert!(!is_stopword("epoll_wait77"));
        assert_eq!(strip_url_prefix("https://example.edu/paper/1", "example.edu"), "/paper/1");
    }
}
