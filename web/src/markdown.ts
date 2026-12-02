/**
 * A deliberately small markdown renderer.
 *
 * The agent answers in light markdown -- tables, bold, the odd list -- and
 * a comparison of five ad hooks against a brand guide is genuinely a table.
 * Rendering it as raw pipes would make the best answers the system produces
 * the hardest ones to read.
 *
 * Why not a markdown library: the model's output is the untrusted part of
 * this page, so whatever renders it is the security boundary. A full parser
 * plus a sanitiser is two dependencies and a configuration to get wrong.
 * This escapes every character of model output first and only then inserts
 * tags from a fixed list, so there is no path from model text to markup.
 */

const escapeHtml = (text: string): string =>
  text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");

/** `[brand-guide.pdf, p. 3]` -> a chip, because citations are the point. */
const CITATION = /\[([^\]\[|]+?\.(?:pdf|txt|md))((?:,\s*p\.\s*\d+)?)\]/gi;

function inline(text: string): string {
  let out = escapeHtml(text);

  // Code first: nothing inside backticks should be formatted further.
  const code: string[] = [];
  out = out.replace(/`([^`]+)`/g, (_, body: string) => {
    code.push(body);
    return `\u0000${code.length - 1}\u0000`;
  });

  out = out
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[\s(])\*([^*\n]+)\*/g, "$1<em>$2</em>")
    .replace(
      CITATION,
      (_, file: string, page: string) =>
        `<span class="cite">${file.trim()}${
          page ? `<span class="cite-page">${page.replace(/^,\s*/, " ")}</span>` : ""
        }</span>`,
    );

  return out.replace(
    /\u0000(\d+)\u0000/g,
    (_, index: string) => `<code>${code[Number(index)]}</code>`,
  );
}

const splitRow = (line: string): string[] =>
  line
    .replace(/^\s*\|/, "")
    .replace(/\|\s*$/, "")
    .split("|")
    .map((cell) => cell.trim());

const isDivider = (line: string): boolean =>
  /^\s*\|?[\s:|-]+\|[\s:|-]*$/.test(line) && line.includes("-");

function table(lines: string[]): string {
  const [head, , ...rest] = lines;
  const headers = splitRow(head);
  const body = rest
    .map((line) => {
      const cells = splitRow(line);
      // Pad or trim so a ragged row cannot break the column alignment.
      const padded = Array.from(
        { length: headers.length },
        (_, i) => cells[i] ?? "",
      );
      return `<tr>${padded.map((c) => `<td>${inline(c)}</td>`).join("")}</tr>`;
    })
    .join("");

  return `<table><thead><tr>${headers
    .map((h) => `<th>${inline(h)}</th>`)
    .join("")}</tr></thead><tbody>${body}</tbody></table>`;
}

function list(lines: string[]): string {
  const ordered = /^\s*\d+[.)]\s/.test(lines[0]);
  const items = lines
    .map(
      (line) =>
        `<li>${inline(line.replace(/^\s*(?:[-*•]|\d+[.)])\s+/, ""))}</li>`,
    )
    .join("");
  return ordered ? `<ol>${items}</ol>` : `<ul>${items}</ul>`;
}

/** Markdown to HTML for the subset the agent actually produces. */
export function renderAnswer(source: string): string {
  const lines = source.replace(/\r\n/g, "\n").split("\n");
  const html: string[] = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];

    if (!line.trim()) {
      i += 1;
      continue;
    }

    // A table needs a header row and the |---|---| divider under it.
    if (line.includes("|") && i + 1 < lines.length && isDivider(lines[i + 1])) {
      const block = [line, lines[i + 1]];
      i += 2;
      while (i < lines.length && lines[i].includes("|") && lines[i].trim()) {
        block.push(lines[i]);
        i += 1;
      }
      html.push(table(block));
      continue;
    }

    const heading = /^(#{1,4})\s+(.*)$/.exec(line);
    if (heading) {
      const level = Math.min(heading[1].length + 2, 6);
      html.push(`<h${level}>${inline(heading[2])}</h${level}>`);
      i += 1;
      continue;
    }

    if (/^\s*(?:[-*•]|\d+[.)])\s+/.test(line)) {
      const block: string[] = [];
      while (i < lines.length && /^\s*(?:[-*•]|\d+[.)])\s+/.test(lines[i])) {
        block.push(lines[i]);
        i += 1;
      }
      html.push(list(block));
      continue;
    }

    const paragraph: string[] = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !lines[i].includes("|") &&
      !/^\s*(?:[-*•]|\d+[.)])\s+/.test(lines[i]) &&
      !/^#{1,4}\s/.test(lines[i])
    ) {
      paragraph.push(lines[i]);
      i += 1;
    }
    if (paragraph.length) {
      html.push(`<p>${inline(paragraph.join("\n")).replace(/\n/g, "<br />")}</p>`);
    } else {
      // A line with a pipe but no divider under it: plain text after all.
      html.push(`<p>${inline(lines[i])}</p>`);
      i += 1;
    }
  }

  return html.join("");
}
