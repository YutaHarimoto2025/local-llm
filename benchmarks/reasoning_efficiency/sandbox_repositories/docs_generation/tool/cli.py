import argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="report-tool")
    parser.add_argument("--input", default="data.csv", help="input CSV file")
    parser.add_argument("--output", default="report.html", help="output HTML file")
    parser.add_argument("--workers", type=int, default=4, help="worker processes")
    parser.add_argument("--dry-run", action="store_true", help="validate without writing")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    print(args)
