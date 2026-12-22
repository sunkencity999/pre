// PRE — did a tool step fail?
//
// Tools answer in words. A failure starts with "Error:" in most of them and
// with "Error <doing something>: …" in many ("Error sending email: …"). The
// server decides once, here, and tells its clients (`failed` on tool_result),
// so the chat card, the Live View, the terminal chat and the outcome log all
// agree — a failed step is never shown with a green tick.

// "Error:" or "Error", a few words, then a colon — on the first line.
const FAILURE_RE = /^Error(?: [^:\n]{1,60})?:/;

/** True when a tool's result reports a failure. */
function failed(output) {
  if (typeof output !== 'string') return false;
  return FAILURE_RE.test(output.trimStart());
}

/** A short label for the failure, for the outcome log: the text after "Error…:". */
function errorClass(output) {
  if (!failed(output)) return null;
  const first = output.trimStart().split('\n')[0];
  return first.replace(FAILURE_RE, '').trim().slice(0, 73) || first.slice(0, 73);
}

module.exports = { failed, errorClass, FAILURE_RE };
