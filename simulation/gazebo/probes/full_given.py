"""E17 paper pair test: no retrieval, bandwidth filter or prior. Keep packet costs."""
import argparse
from pathlib import Path
from unittest.mock import patch

import paired_images
from paired_prepare import ORDER


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('pairs',type=Path)
    cli.add_argument('out',type=Path)
    args = cli.parse_args()
    # Table II supplies the two exposures. No finite archive cap is enforced;
    # all serialized byte accounting, verification and solver settings remain.
    with patch.object(paired_images,'CAP',float('inf')):
        paired_images.compare(args.root,args.pairs,args.out,ORDER)
