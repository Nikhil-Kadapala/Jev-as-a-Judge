import { useState, type ReactNode } from "react";

/** A <details> whose content is rendered only once it has been opened, so a page of ten samples
 *  with nested JSON stays light. */
export function LazyDetails({
  summary,
  children,
  defaultOpen = false,
  className,
  summaryClassName,
}: {
  summary: ReactNode;
  children: () => ReactNode;
  defaultOpen?: boolean;
  className?: string;
  summaryClassName?: string;
}) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <details
      open={open}
      className={className}
      onToggle={(e) => setOpen((e.currentTarget as HTMLDetailsElement).open)}
    >
      <summary className={summaryClassName}>{summary}</summary>
      {open && children()}
    </details>
  );
}
