"""Command-line entry point for the package scaffold."""

import argparse

from . import __version__


def main() -> None:
    """Print package version and brief usage information."""
    parser = argparse.ArgumentParser(
        prog="julia-mandelbrot",
        description="Research package for market-state indicator columns.",
        epilog="Indicator calculations and data adapters are not yet implemented.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version", action="version", version=f"julia-mandelbrot {__version__}"
    )
    parser.parse_args()
    print(f"julia-mandelbrot {__version__}")
    parser.print_help()


if __name__ == "__main__":
    main()
