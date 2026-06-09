#!/usr/bin/env python3
"""Monitor Slurm jobs and validate output CSVs as they complete."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

REPO = Path('/home/20231370/finsight_persist/FinSight_AI').resolve()
JOB_SPECS = {
    5413488: {
        'ticker': 'TSLA',
        'output_csv': REPO / 'outputs' / 'tsla_daily_news_features_horizon_trust.csv',
        'log_prefix': 'news_TSLA_ht',
    },
    5413489: {
        'ticker': 'XOM',
        'output_csv': REPO / 'outputs' / 'xom_daily_news_features_horizon_trust.csv',
        'log_prefix': 'news_XOM_ht',
    },
    5413490: {
        'ticker': 'BA',
        'output_csv': REPO / 'outputs' / 'ba_daily_news_features_horizon_trust.csv',
        'log_prefix': 'news_BA_ht',
    },
    5413491: {
        'ticker': 'WMT',
        'output_csv': REPO / 'outputs' / 'wmt_daily_news_features_horizon_trust.csv',
        'log_prefix': 'news_WMT_ht',
    },
}

REQUIRED_COLS = {
    'date', 'ticker', 'has_news',
    'news_horizon_mean', 'news_horizon_std',
    'news_trust_mean', 'news_trust_std',
}


def get_job_status(job_id: int) -> str | None:
    """Get status of a Slurm job. Returns None if not found."""
    try:
        result = subprocess.run(
            ['squeue', '-j', str(job_id), '--format=%T'],
            capture_output=True, text=True, timeout=10
        )
        if result.returncode == 0:
            lines = result.stdout.strip().split('\n')
            if len(lines) >= 2:
                return lines[1].strip()
    except Exception as e:
        print(f"Error checking job {job_id}: {e}", file=sys.stderr)
    return None


def validate_csv(job_id: int, spec: dict) -> dict:
    """Validate a single output CSV."""
    ticker = spec['ticker']
    csv_path = spec['output_csv']
    results = {
        'job_id': job_id,
        'ticker': ticker,
        'output_csv': str(csv_path),
        'status': 'UNKNOWN',
        'error': None,
    }

    if not csv_path.exists():
        results['status'] = 'MISSING'
        results['error'] = f"CSV not found: {csv_path}"
        return results

    try:
        df = pd.read_csv(csv_path)
        
        # Basic checks
        results['rows'] = len(df)
        results['status'] = 'VALID' if len(df) > 0 else 'EMPTY'
        
        # Date range
        if 'date' in df.columns:
            results['date_min'] = str(df['date'].min())
            results['date_max'] = str(df['date'].max())
            duplicate_dates = df['date'].duplicated().sum()
            results['duplicate_dates'] = int(duplicate_dates)
        else:
            results['error'] = "Missing 'date' column"
            results['status'] = 'INVALID_SCHEMA'
            return results
        
        # News coverage
        if 'has_news' in df.columns:
            news_days = int((df['has_news'] > 0).sum())
            results['news_days'] = news_days
            if 'news_count' in df.columns:
                results['linked_articles'] = int(df['news_count'].sum())
        
        # Horizon/trust columns
        horizon_cols = [c for c in df.columns if 'horizon' in c.lower()]
        trust_cols = [c for c in df.columns if 'trust' in c.lower()]
        results['horizon_cols'] = horizon_cols
        results['trust_cols'] = trust_cols
        results['horizon_present'] = len(horizon_cols) > 0
        results['trust_present'] = len(trust_cols) > 0
        
        # Check for all-missing values
        horizon_missing = all(df[c].isna().all() for c in horizon_cols) if horizon_cols else False
        trust_missing = all(df[c].isna().all() for c in trust_cols) if trust_cols else False
        results['horizon_all_missing'] = horizon_missing
        results['trust_all_missing'] = trust_missing
        
        # Schema validation
        missing_required = REQUIRED_COLS - set(df.columns)
        if missing_required:
            results['error'] = f"Missing required columns: {missing_required}"
            results['status'] = 'INVALID_SCHEMA'
        else:
            results['status'] = 'VALID'
        
    except Exception as e:
        results['status'] = 'ERROR'
        results['error'] = str(e)
    
    return results


def main():
    print(f"\n{'='*80}")
    print(f"Monitoring Slurm jobs: {list(JOB_SPECS.keys())}")
    print(f"Started at: {datetime.now().isoformat()}")
    print(f"{'='*80}\n")
    
    job_ids = list(JOB_SPECS.keys())
    completed = set()
    validation_results = {}
    
    while len(completed) < len(job_ids):
        statuses = {}
        for job_id in job_ids:
            status = get_job_status(job_id)
            statuses[job_id] = status
            
            if job_id not in completed:
                if status in ('COMPLETED', 'FAILED', 'CANCELLED'):
                    print(f"[{datetime.now().isoformat()}] Job {job_id} ({JOB_SPECS[job_id]['ticker']}): {status}")
                    completed.add(job_id)
                    
                    # Validate immediately
                    result = validate_csv(job_id, JOB_SPECS[job_id])
                    validation_results[job_id] = result
                    print(f"  Validation: {result['status']}")
                    if result.get('error'):
                        print(f"  Error: {result['error']}")
        
        if len(completed) < len(job_ids):
            # Print running summary
            running = len([s for s in statuses.values() if s == 'RUNNING'])
            print(f"[{datetime.now().isoformat()}] {running} jobs running, {len(completed)} completed", end='\r')
            time.sleep(30)  # Check every 30 seconds
    
    # Final report
    print(f"\n\n{'='*80}")
    print("FINAL VALIDATION REPORT")
    print(f"{'='*80}\n")
    
    report = []
    for job_id in job_ids:
        if job_id in validation_results:
            r = validation_results[job_id]
            report.append({
                'job_id': r['job_id'],
                'ticker': r['ticker'],
                'output_csv': Path(r['output_csv']).name,
                'rows': r.get('rows', 'N/A'),
                'date_min': r.get('date_min', 'N/A'),
                'date_max': r.get('date_max', 'N/A'),
                'news_days': r.get('news_days', 'N/A'),
                'linked_articles': r.get('linked_articles', 'N/A'),
                'horizon_present': r.get('horizon_present', False),
                'trust_present': r.get('trust_present', False),
                'duplicate_dates': r.get('duplicate_dates', 0),
                'status': r['status'],
            })
    
    df_report = pd.DataFrame(report)
    print(df_report.to_string(index=False))
    
    # Summary
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")
    print(f"Total jobs: {len(job_ids)}")
    print(f"Completed: {len(completed)}")
    valid = sum(1 for r in validation_results.values() if r['status'] == 'VALID')
    print(f"Valid outputs: {valid}")
    
    if len(completed) == len(job_ids):
        print(f"\n✅ All jobs completed at {datetime.now().isoformat()}")
    else:
        print(f"\n⚠️  Not all jobs finished; re-run this script to check again.")


if __name__ == '__main__':
    main()
