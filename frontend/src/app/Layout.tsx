import { NavLink, Outlet } from "react-router";
import { cx } from "@/shared/lib/cx";
import { paths } from "@/shared/lib/routes";
import styles from "./Layout.module.css";

const NAV = [
  { to: paths.dashboard, label: "Tổng quan", end: true },
  { to: paths.roadmap, label: "Lộ trình", end: false },
  { to: paths.lab, label: "Lab", end: false },
  { to: paths.notes, label: "Ghi chú", end: false },
] as const;

function Logo() {
  return (
    <svg width="22" height="22" viewBox="0 0 22 22" aria-hidden="true" focusable="false">
      <rect width="22" height="22" rx="6" fill="var(--text)" />
      <path d="M6 15l3.5-7 3 5 1.5-2.5L16 15" stroke="var(--on-accent)" strokeWidth="1.6" fill="none" strokeLinejoin="round" />
    </svg>
  );
}

export function Layout() {
  return (
    <>
      <a className={styles.skip} href="#main">
        Bỏ qua tới nội dung
      </a>
      <header className={styles.header}>
        <NavLink to={paths.dashboard} className={cx(styles.brand)} aria-label="LLM Lab, về trang tổng quan">
          <Logo />
          <span className={styles.brandText}>LLM Lab</span>
        </NavLink>
        <nav aria-label="Chính" className={styles.nav}>
          {NAV.map(({ to, label, end }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              className={({ isActive }) => cx(styles.link, isActive && styles.active)}
            >
              {label}
            </NavLink>
          ))}
        </nav>
      </header>
      <main id="main" tabIndex={-1}>
        <Outlet />
      </main>
    </>
  );
}
