#!/usr/bin/env python3
from __future__ import annotations

from _bootstrap import bootstrap_repo_src

bootstrap_repo_src()

from urbangs_depth.cli.run_stage import main


if __name__ == "__main__":
    main()
