"""E7 support: reproduce E6's paired shortlists once, independently of drift."""
import argparse
import json
from pathlib import Path

import cv2

from terminal_sparse import schedules, td, sha
from terminal_sparse_bank import provenance


def prepare(folder, out):
    if out.exists():
        raise FileExistsError(out)
    cv2.setNumThreads(1)
    identity = provenance(folder)
    plans = []
    for shape, kept, side, orders in schedules(td.load(folder)):
        plans.append(dict(shape=shape,kept=kept,omit=side,checks=len(orders['image']),
                          order={name:sorted(ids,key=ids.get) for name,ids in orders.items()}))
    if identity!=provenance(folder):
        raise ValueError('Inputs changed')
    with out.open('x') as stream:
        json.dump(dict(inputs=identity, plans=plans,source=sha(Path(__file__))),stream)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    prepare(**vars(parser.parse_args()))
