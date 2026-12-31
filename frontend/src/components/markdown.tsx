"use client";

import { memo, type ComponentProps } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { rehypeCitations } from "@/lib/rehype-citations";

/**
 * Renders model output, which is untrusted. Raw HTML stays inert text and unsafe link protocols
 * are dropped, both by react-markdown's defaults. Images are not loaded: text injected through a
 * document could otherwise make the browser send data to any server in an image address.
 */
export const Markdown = memo(function Markdown({
  text,
  labels,
  onCite,
}: {
  text: string;
  labels: ReadonlySet<number>;
  onCite: (label: number) => void;
}) {
  return (
    <div className="prose min-w-0 break-words">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        rehypePlugins={[[rehypeCitations, { labels }]]}
        components={{
          img: ({ alt }) => <span className="text-muted">[image: {alt || "no description"}]</span>,
          a: ({ href, children }) => (
            <a href={href} target="_blank" rel="noopener noreferrer nofollow">
              {children}
            </a>
          ),
          table: ({ children }) => (
            <div className="overflow-x-auto">
              <table>{children}</table>
            </div>
          ),
          // Only the citation plugin creates buttons.
          button: (props: ComponentProps<"button"> & { "data-label"?: string }) => {
            const label = Number(props["data-label"]);
            return (
              <button
                type="button"
                onClick={() => onCite(label)}
                aria-label={`Show source ${label}`}
                className="mx-0.5 inline-flex min-w-5 items-center justify-center rounded border border-accent bg-accent-wash px-1 text-[13px] leading-[18px] font-bold text-accent hover:bg-accent hover:text-on-accent"
              >
                {label}
              </button>
            );
          },
        }}
      >
        {text}
      </ReactMarkdown>
    </div>
  );
});
