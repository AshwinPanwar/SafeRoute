interface Node {
  type: string;
  tagName?: string;
  value?: string;
  properties?: Record<string, unknown>;
  children?: Node[];
}

const LABEL = /\[(\d{1,3})\]/g;
// The same rule as backend/app/rag/citations.py: "a[1]" and "my_list[1]" are indexes, and a label
// after "]", "[", "\\" or "!" is part of other notation.
const NOT_A_CITATION = /(?:(?<!\w)[a-z]|\w*_\w*|[\][\\!])$/;
const OPAQUE = new Set(["code", "pre", "a"]);

/**
 * A rehype plugin that turns `[n]` into a button, but only when source n exists. It works on the
 * parsed tree rather than on the Markdown text, so array[1] inside code stays code.
 */
export function rehypeCitations({ labels }: { labels: ReadonlySet<number> }) {
  return (tree: Node) => visit(tree, labels);
}

function visit(node: Node, labels: ReadonlySet<number>) {
  if (!node.children || (node.tagName && OPAQUE.has(node.tagName))) return;
  node.children = node.children.flatMap((child) => {
    if (child.type === "text") return split(child.value ?? "", labels);
    visit(child, labels);
    return [child];
  });
}

function split(text: string, labels: ReadonlySet<number>): Node[] {
  const nodes: Node[] = [];
  let end = 0;
  let afterCitation = 0;
  for (const match of text.matchAll(LABEL)) {
    const adjacent = match.index > 0 && match.index === afterCitation;
    if (!adjacent && NOT_A_CITATION.test(text.slice(Math.max(0, match.index - 100), match.index))) continue;
    afterCitation = match.index + match[0].length;
    const label = Number(match[1]);
    if (!labels.has(label)) continue;
    if (match.index > end) nodes.push({ type: "text", value: text.slice(end, match.index) });
    nodes.push({
      type: "element",
      tagName: "button",
      properties: { dataLabel: String(label) },
      children: [{ type: "text", value: String(label) }],
    });
    end = match.index + match[0].length;
  }
  if (end < text.length) nodes.push({ type: "text", value: text.slice(end) });
  return nodes;
}
