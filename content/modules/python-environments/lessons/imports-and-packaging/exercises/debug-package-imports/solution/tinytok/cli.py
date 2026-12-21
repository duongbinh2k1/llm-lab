import argparse

from tinytok.vocab import describe, encode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tinytok", description="Print the token ids of a text.")
    parser.add_argument("text", nargs="?")
    parser.add_argument("--info", action="store_true", help="print the version and vocabulary size")
    args = parser.parse_args(argv)
    if args.info:
        print(describe())
    elif args.text is None:
        parser.error("give a text or --info")
    else:
        print(" ".join(str(i) for i in encode(args.text)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
