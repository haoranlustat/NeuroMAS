"""Structure-aware prompts and text-message routing."""

import re

SECTION_RE = re.compile("TO\\s*#\\s*(\\d+)\\s*[:：]", re.IGNORECASE)


def parse_sections(text, num_recipients, sec_max_chars=200):
    matches = list(SECTION_RE.finditer(text))
    if not matches:
        fb = text.strip()[:sec_max_chars] if text.strip() else "(empty)"
        return ([fb] * num_recipients, False)
    sections = [None] * num_recipients
    for i, m in enumerate(matches):
        pos = int(m.group(1)) - 1
        if not 0 <= pos < num_recipients:
            continue
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        if sections[pos] is None:
            sections[pos] = text[start:end].strip()[:sec_max_chars]
    fb = text.strip()[:sec_max_chars] if text.strip() else "(empty)"
    for i in range(num_recipients):
        if sections[i] is None:
            sections[i] = fb
    return (sections, True)


def _final_instruction(task, q):
    if task.kind == "code":
        return f"\nProvide the function body:\n{q}"
    return f"\n{task.answer_format}"


def node_prompt(task, topo, layer, node, q, incoming):
    nl = len(topo)
    total = sum(topo)
    h = f"[Network: {nl}-layer {'-'.join(map(str, topo))}, {total} nodes | Layer {layer + 1}/{nl}, Position {node + 1}/{topo[layer]}]"
    parts = [h, f"\nPROBLEM:\n{q}"]
    if incoming:
        prev = "\n".join(
            [f"[from L{fl + 1}P{fp + 1}]: {msg}" for fl, fp, msg in incoming]
        )
        parts.append(f"\nPREVIOUS:\n{prev}")
    if layer == nl - 1:
        parts.append(_final_instruction(task, q))
    else:
        nxt = topo[layer + 1]
        fmt = "\n".join(
            [f"TO #{k + 1}: <message for downstream node {k + 1}>" for k in range(nxt)]
        )
        parts.append(f"\nWrite a private message to each downstream node:\n{fmt}")
    return "\n".join(parts)


def sum_prompt(task, topo, q, all_text):
    nl = len(topo)
    total = sum(topo)
    h = f"[Summarizer | Network: {nl}-layer {'-'.join(map(str, topo))}, {total} nodes]"
    return (
        f"{h}\n\nPROBLEM:\n{q}\n\nALL OUTPUTS:\n{all_text}{_final_instruction(task, q)}"
    )
