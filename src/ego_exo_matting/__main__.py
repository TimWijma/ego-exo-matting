import sys

if len(sys.argv) > 1 and sys.argv[1] in ("--config", "--resume", "--dry-run", "--overwrite"):
    from .cli import main
else:
    from .commands import main

main()
