import { Sidebar, UnderChrome } from "verx/navigation";

/**
 * Legacy native searchable sidebar + padded content column.
 * Unused by atelier shell (no sidebar chromeCap / LabSidebarLayout mounts).
 * Kept for reference until CommandPalette + rail replace category browsing.
 */
export function LabSidebarLayout(props: { children: JSX.Element }) {
  return (
    <>
      <Sidebar native searchable placeholder="Search demos" width={220} max={360} />
      <UnderChrome class="flex-1 w-full h-full flex-col" chrome="pad">
        {props.children}
      </UnderChrome>
    </>
  );
}
