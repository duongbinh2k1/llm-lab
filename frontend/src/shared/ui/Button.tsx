import type { ButtonHTMLAttributes, ReactNode, Ref } from "react";
import { Link, type LinkProps } from "react-router";
import { cx } from "@/shared/lib/cx";
import styles from "./Button.module.css";

export type ButtonVariant = "primary" | "secondary" | "ghost";

function classes(variant: ButtonVariant, extra?: string): string {
  return cx(styles.button, styles[variant], extra);
}

type ButtonProps = ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: ButtonVariant;
  ref?: Ref<HTMLButtonElement>;
  /**
   * Work in progress: the button ignores clicks but keeps focus. `disabled` would blur it, dropping
   * keyboard and screen-reader users to <body> exactly when the result is about to appear.
   */
  busy?: boolean;
};

export function Button({ variant = "secondary", className, type = "button", busy = false, onClick, ...rest }: ButtonProps) {
  return (
    <button
      type={type}
      className={classes(variant, className)}
      aria-disabled={busy || undefined}
      onClick={(event) => {
        if (busy) {
          event.preventDefault();
          return;
        }
        onClick?.(event);
      }}
      {...rest}
    />
  );
}

type ButtonLinkProps = LinkProps & { variant?: ButtonVariant; children: ReactNode };

/** A navigation that looks like a button: still an <a>, so it opens in a new tab and reads as a link. */
export function ButtonLink({ variant = "secondary", className, ...rest }: ButtonLinkProps) {
  return <Link className={classes(variant, typeof className === "string" ? className : undefined)} {...rest} />;
}
