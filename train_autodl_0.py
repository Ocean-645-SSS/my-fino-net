"""Compatibility entry point for the paper-aligned FINO baseline.

The training implementation lives only in ``src.train_autodl_0``.  Keeping
this thin forwarder prevents the old root-level copy from drifting apart.
"""

from src.train_autodl_0 import main


if __name__ == "__main__":
    main()
