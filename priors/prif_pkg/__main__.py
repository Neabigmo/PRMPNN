from .cli import main


# Required by Windows' spawn multiprocessing mode. Without this guard every
# parser worker re-enters the CLI, loads both GPU priors, and exhausts VRAM.
if __name__ == '__main__':
    raise SystemExit(main())
