"""Quote-aware pipeline/sequence splitting for agent.redact's command classifiers (moved from agent.redact)."""


def _command_segments(command: str) -> list[str]:
    """Pipeline/sequence segments, split on unquoted ``| ; &`` and newlines so an
    ``awk '{print $1; print $2}'`` program or ``grep 'foo|bar'`` pattern stays one
    segment. Backslash is not an escape (Windows ``C:\\Users\\...``).

    Newlines split because a multi-line script is a sequence of independent commands: a
    heredoc or ``echo`` preamble on line 1 must not hide a ``cat secret.env`` on line 3.
    Without this the script was one segment whose first token (``echo``) is not a reader,
    so the ENV/assignment passes stayed off and the file printed verbatim."""
    segments: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    for ch in command:
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in "'\"":
            quote = ch
            buf.append(ch)
            continue
        if ch in "|;&\n":
            seg = "".join(buf).strip()
            if seg:
                segments.append(seg)
            buf = []
            continue
        buf.append(ch)
    seg = "".join(buf).strip()
    if seg:
        segments.append(seg)
    return segments
