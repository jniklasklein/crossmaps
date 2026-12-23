"""Compact final-profile receipts; the individual frozen stock baselines are separate."""
import argparse
import json
from pathlib import Path

from compare_encounter_trials import summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--pair',nargs=3,metavar=('COHORT','FROZEN_STOCK','FINAL_PROFILE'),action='append',required=True)
    a=p.parse_args()
    result={}
    for label,control,treatment in a.pair:
        cohort='archived_normal' if label.startswith('archived_') else label
        if label in result:raise ValueError('Duplicate recording')
        report=summary({'stock':Path(control),'final':Path(treatment)},cohort)
        row=report['arms']['final'];stock=report['arms']['stock']
        if not (row['encounter_enabled'] and row['material_veto_enabled'] and row['strict_retry_enabled']):
            raise ValueError('Not the final profile')
        result[label]=dict(matched=report['matched'],stock_receipt=stock['receipt_sha256'],final=row)
    with a.out.open('x') as out:
        json.dump({'schema':1,'cohorts':result,'scope':'Same chronological, native local-camera inputs within each stock/treatment pair. Final profile = encounter recovery + material veto + bounded strict appearance/depth retry. Nonconcurrent archival captures are never scored as simultaneous.'},
                  out,indent=2,allow_nan=False);out.write('\n')
